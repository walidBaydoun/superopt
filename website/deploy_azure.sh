#!/usr/bin/env bash
# Put the demo website online with Azure Container Apps, or publish the newest image there. For a student account; see README.md.
set -euo pipefail

name=superopt-demo
image=ghcr.io/walidbaydoun/superopt-demo

# The image is built on GitHub, because student accounts may not build images. It has to be public.
token=$(curl -fsS "https://ghcr.io/token?scope=repository:walidbaydoun/superopt-demo:pull" 2>/dev/null | sed 's/.*"token":"\([^"]*\)".*/\1/') || token=
digest=$(curl -fsSI -H "Authorization: Bearer $token" -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.oci.image.manifest.v1+json" \
  "https://ghcr.io/v2/walidbaydoun/superopt-demo/manifests/latest" 2>/dev/null | tr -d '\r' | sed -n 's/^docker-content-digest: //Ip') || digest=
if [ -z "$digest" ]; then
  echo "The image $image is not there yet, or not public." >&2
  exit 1
fi

echo "Account: $(az account show --query name --output tsv)"
for part in Microsoft.App Microsoft.OperationalInsights; do az provider register --namespace "$part" --wait; done

if az containerapp show --name "$name" --resource-group "$name" --output none 2>/dev/null; then
  az containerapp update --name "$name" --resource-group "$name" --image "$image@$digest" --output none
else
  # A student account may use only about five regions, different ones for everybody; a policy of the account lists them
  allowed=$(az policy assignment list --query "[].parameters.listOfAllowedLocations.value[]" --output tsv 2>/dev/null || true)
  regions=${REGION:-${allowed:-westeurope francecentral italynorth uaenorth swedencentral}}
  az group show --name "$name" --output none 2>/dev/null || az group create --name "$name" --location "$(echo $regions | cut -d' ' -f1)" --output none
  done=
  for region in $regions; do
    echo "Trying the region $region (this takes some minutes) ..."
    if az containerapp env create --name "$name-$region" --resource-group "$name" --location "$region" --logs-destination none --output none; then
      done=$region
      break
    fi
  done
  [ -n "$done" ] || { echo "No region accepted the website. The messages above say why." >&2; exit 1; }
  # At most one server; none while nobody visits
  az containerapp create --name "$name" --resource-group "$name" --environment "$name-$done" --image "$image@$digest" --ingress external --target-port 8080 \
    --cpu 1 --memory 2Gi --min-replicas 0 --max-replicas 1 --output none
fi

echo
echo "The website is online: https://$(az containerapp show --name "$name" --resource-group "$name" --query properties.configuration.ingress.fqdn --output tsv)"
