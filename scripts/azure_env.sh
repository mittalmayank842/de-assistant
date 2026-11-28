#!/usr/bin/env bash
# Export the Azure OpenAI and Azure AI Search settings for local runs, read through the Azure CLI (az login).
# Usage:  source scripts/azure_env.sh        Nothing secret is stored in the repo.
RG=${RG:-de-assistant-rg}
AOAI_NAME=$(az cognitiveservices account list -g "$RG" --query "[?kind=='OpenAI'].name | [0]" -o tsv)
export AZURE_OPENAI_ENDPOINT=$(az cognitiveservices account show -g "$RG" -n "$AOAI_NAME" --query properties.endpoint -o tsv)
export AZURE_OPENAI_KEY=$(az cognitiveservices account keys list -g "$RG" -n "$AOAI_NAME" --query key1 -o tsv)
SEARCH_NAME=$(az search service list -g "$RG" --query "[0].name" -o tsv 2>/dev/null)
if [ -n "$SEARCH_NAME" ]; then
  export AZURE_SEARCH_ENDPOINT="https://$SEARCH_NAME.search.windows.net"
  export AZURE_SEARCH_KEY=$(az search admin-key show -g "$RG" --service-name "$SEARCH_NAME" --query primaryKey -o tsv)
fi
echo "Azure OpenAI: ${AZURE_OPENAI_ENDPOINT:-not found}   Azure AI Search: ${AZURE_SEARCH_ENDPOINT:-not found}"
