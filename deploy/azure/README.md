# Deploying to Azure Container Apps

Status: **not yet run.** The commands below are the standard path for a container with a Dockerfile.
Nothing in this repository has been deployed to Azure, and the Docker image has not been built in the
environment where this was written. Run it once, fix whatever breaks, and then record the result here.

## One-off setup

```bash
az login
az extension add --name containerapp --upgrade
az provider register --namespace Microsoft.App
az provider register --namespace Microsoft.OperationalInsights
az group create --name rg-grounded-rag --location westeurope
```

## Deploy from this repository

```bash
az containerapp up \
  --name grounded-rag \
  --resource-group rg-grounded-rag \
  --location westeurope \
  --source . \
  --ingress external \
  --target-port 8000 \
  --env-vars RAG_GENERATOR=extractive RAG_RETRIEVER=hybrid
```

`--source .` builds the image from the Dockerfile in the cloud, so no local Docker is needed. The command
prints the app URL when it finishes.

## Check it

```bash
URL=$(az containerapp show -n grounded-rag -g rg-grounded-rag --query properties.configuration.ingress.fqdn -o tsv)
curl https://$URL/health
curl -X POST https://$URL/ask -H 'Content-Type: application/json' -d '{"question": "What is the rule of 72 used for?"}'
```

## Clean up

```bash
az group delete --name rg-grounded-rag --yes
```

Delete the resource group when you are done, so nothing keeps billing. Check the current Azure pricing and
free grants for Container Apps before leaving anything running.

## Deploy from GitHub Actions

`.github/workflows/deploy-azure.yml` runs the same `az containerapp up` command on demand (manual trigger only).
It needs one repository secret, `AZURE_CREDENTIALS`, holding the JSON from
`az ad sp create-for-rbac --sdk-auth --role contributor --scopes /subscriptions/<id>/resourceGroups/rg-grounded-rag`.
Create the resource group first, because the service principal is scoped to it. This workflow has not been run.
