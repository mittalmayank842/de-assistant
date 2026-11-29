#!/usr/bin/env bash
# One-time AWS setup for the Lambda deploy. Run from the repo root after `aws configure`, `az login` and `gh auth login`:
#   bash deploy/aws/setup.sh
# Creates, idempotently:
#   1. an ECR repository (scan on push, keeps only the last 3 images so storage stays near the free tier)
#   2. the Lambda execution role (CloudWatch Logs only)
#   3. GitHub's OIDC identity provider in IAM
#   4. a deploy role that only this repo's main branch can assume, with just the ECR/Lambda/SSM rights it needs
#   5. SSM SecureString parameters holding the Azure OpenAI / AI Search settings (read through `az`)
#   6. the GitHub repo variables AWS_ROLE_ARN and AWS_REGION, which switch on .github/workflows/aws-deploy.yml
# No AWS access key is stored in GitHub or in this repo: CI exchanges its OIDC token for a short role session.
set -euo pipefail

# The CLI's Region. Accounts made with AWS's new sign-up are a "project" tied to one Region that can't be changed
# (Indian addresses get Sydney, ap-southeast-2), so everything is created there.
REGION=${AWS_REGION:-$(aws configure get region || echo ap-southeast-2)}
REPO=${GITHUB_REPO:-mittalmayank842/de-assistant}
NAME=de-assistant
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
echo "AWS account $ACCOUNT, region $REGION, GitHub repo $REPO"

# 1. ECR repository
if ! aws ecr describe-repositories --repository-names "$NAME" --region "$REGION" >/dev/null 2>&1; then
  aws ecr create-repository --repository-name "$NAME" --region "$REGION" \
    --image-scanning-configuration scanOnPush=true >/dev/null
fi
aws ecr put-lifecycle-policy --repository-name "$NAME" --region "$REGION" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"keep the last 3 images","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":3},"action":{"type":"expire"}}]}' >/dev/null
# Let the Lambda service (only for this function) pull the image, so the deploy role never needs to edit this policy
aws ecr set-repository-policy --repository-name "$NAME" --region "$REGION" --policy-text "{\"Version\":\"2012-10-17\",
  \"Statement\":[{\"Sid\":\"LambdaECRImageRetrievalPolicy\",\"Effect\":\"Allow\",\"Principal\":{\"Service\":\"lambda.amazonaws.com\"},
  \"Action\":[\"ecr:BatchGetImage\",\"ecr:GetDownloadUrlForLayer\"],
  \"Condition\":{\"StringLike\":{\"aws:sourceArn\":\"arn:aws:lambda:$REGION:$ACCOUNT:function:$NAME*\"}}}]}" >/dev/null

# 2. Lambda execution role
LAMBDA_ROLE=$NAME-lambda
if ! aws iam get-role --role-name "$LAMBDA_ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$LAMBDA_ROLE" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  aws iam attach-role-policy --role-name "$LAMBDA_ROLE" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
fi

# 3. GitHub OIDC provider (AWS validates GitHub's certificate itself; the thumbprint is only kept for older CLIs)
OIDC=token.actions.githubusercontent.com
if ! aws iam list-open-id-connect-providers --query 'OpenIDConnectProviderList[].Arn' --output text | grep -q "$OIDC"; then
  aws iam create-open-id-connect-provider --url "https://$OIDC" --client-id-list sts.amazonaws.com \
    --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 >/dev/null
fi

# 4. Deploy role: trusted only by workflows running on this repo's main branch. GitHub may present the subject with
#    immutable owner/repo IDs (repo:owner@id/name@id:...) instead of names, as this repo does; trust both forms.
DEPLOY_ROLE=$NAME-github-deploy
OWNER_ID=$(gh api "repos/$REPO" --jq .owner.id); REPO_ID=$(gh api "repos/$REPO" --jq .id)
TRUST=$(cat <<JSON
{"Version":"2012-10-17","Statement":[{"Effect":"Allow",
  "Principal":{"Federated":"arn:aws:iam::$ACCOUNT:oidc-provider/$OIDC"},
  "Action":"sts:AssumeRoleWithWebIdentity",
  "Condition":{"StringEquals":{"$OIDC:aud":"sts.amazonaws.com","$OIDC:sub":["repo:$REPO:ref:refs/heads/main",
    "repo:${REPO%%/*}@$OWNER_ID/${REPO##*/}@$REPO_ID:ref:refs/heads/main"]}}}]}
JSON
)
if aws iam get-role --role-name "$DEPLOY_ROLE" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$DEPLOY_ROLE" --policy-document "$TRUST"
else
  aws iam create-role --role-name "$DEPLOY_ROLE" --assume-role-policy-document "$TRUST" >/dev/null
fi
FN=arn:aws:lambda:$REGION:$ACCOUNT:function:$NAME
POLICY=$(cat <<JSON
{"Version":"2012-10-17","Statement":[
  {"Effect":"Allow","Action":"ecr:GetAuthorizationToken","Resource":"*"},
  {"Effect":"Allow","Action":["ecr:BatchCheckLayerAvailability","ecr:InitiateLayerUpload","ecr:UploadLayerPart",
    "ecr:CompleteLayerUpload","ecr:PutImage","ecr:BatchGetImage","ecr:GetDownloadUrlForLayer"],
   "Resource":"arn:aws:ecr:$REGION:$ACCOUNT:repository/$NAME"},
  {"Effect":"Allow","Action":["lambda:GetFunction","lambda:CreateFunction","lambda:UpdateFunctionCode",
    "lambda:UpdateFunctionConfiguration","lambda:GetFunctionConfiguration","lambda:PutFunctionConcurrency",
    "lambda:CreateFunctionUrlConfig","lambda:GetFunctionUrlConfig","lambda:AddPermission","lambda:GetPolicy"],
   "Resource":"$FN"},
  {"Effect":"Allow","Action":"iam:PassRole","Resource":"arn:aws:iam::$ACCOUNT:role/$LAMBDA_ROLE",
   "Condition":{"StringEquals":{"iam:PassedToService":"lambda.amazonaws.com"}}},
  {"Effect":"Allow","Action":"ssm:GetParameters","Resource":"arn:aws:ssm:$REGION:$ACCOUNT:parameter/$NAME/*"},
  {"Effect":"Allow","Action":"kms:Decrypt","Resource":"*",
   "Condition":{"StringEquals":{"kms:ViaService":"ssm.$REGION.amazonaws.com"}}}]}
JSON
)
aws iam put-role-policy --role-name "$DEPLOY_ROLE" --policy-name deploy --policy-document "$POLICY"

# 5. Azure settings into SSM Parameter Store (SecureString, AWS-managed KMS key; values go through a 0600 temp file,
#    never the command line)
# shellcheck source=/dev/null
source scripts/azure_env.sh
TMP=$(mktemp); chmod 600 "$TMP"; trap 'rm -f "$TMP"' EXIT
for KEY in AZURE_OPENAI_ENDPOINT AZURE_OPENAI_KEY AZURE_SEARCH_ENDPOINT AZURE_SEARCH_KEY; do
  [ -n "${!KEY:-}" ] || { echo "missing $KEY: is az logged in?"; exit 1; }
  printf %s "${!KEY}" > "$TMP"
  aws ssm put-parameter --name "/$NAME/$KEY" --type SecureString --value "file://$TMP" \
    --overwrite --region "$REGION" >/dev/null
done

# 6. Switch the workflow on
gh variable set AWS_ROLE_ARN --repo "$REPO" --body "arn:aws:iam::$ACCOUNT:role/$DEPLOY_ROLE"
gh variable set AWS_REGION --repo "$REPO" --body "$REGION"
echo "Done. Run the 'Deploy to AWS Lambda' workflow (or push to main); it creates the function and prints its URL."
