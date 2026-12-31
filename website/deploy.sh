#!/usr/bin/env bash
# Put the demo website online with Google Cloud Run, or publish a newer version of it. See README.md.
set -euo pipefail

name=superopt-demo
region=${REGION:-europe-west1}
root=$(cd "$(dirname "$0")/.." && pwd)
project=$(gcloud config get-value project 2>/dev/null || true)
if [ -z "$project" ] || [ "$project" = "(unset)" ]; then
  echo "Choose the project first: gcloud config set project YOUR_PROJECT_ID" >&2
  exit 1
fi
echo "Putting $name online in the project $project ($region)."

gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com --project "$project"

# Google's own step for new projects: the account that builds the image may do so
number=$(gcloud projects describe "$project" --format 'value(projectNumber)')
gcloud projects add-iam-policy-binding "$project" --member "serviceAccount:$number-compute@developer.gserviceaccount.com" \
  --role roles/run.builder --condition None --quiet > /dev/null

# Cloud Run wants the Dockerfile in the main folder, and only what the image needs is uploaded
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
cp -r "$root"/{pyproject.toml,setup.py,MANIFEST.in,README.md,LICENSE,superopt,website} "$stage"
mkdir "$stage/docs" && cp "$root/docs/pypi.md" "$stage/docs"
rm -f "$stage"/superopt/native/*.so
cp "$root/website/Dockerfile" "$stage/Dockerfile"

# At most one server, so that the cost has a ceiling; none while nobody visits
deploy() {
  gcloud run deploy "$name" --source "$stage" --project "$project" --region "$region" --allow-unauthenticated --quiet \
    --cpu 2 --memory 2Gi --min-instances 0 --max-instances 1 --concurrency 40 --timeout 300 --cpu-boost --execution-environment gen2
}
deploy || { echo "Trying once more in two minutes: in a new project the permission above takes that long to work."; sleep 120; deploy; }

# Old images would fill the free storage: only the last two are kept
rules=$stage/rules.json
echo '[{"name": "old", "action": {"type": "Delete"}, "condition": {"olderThan": "1d", "tagState": "any"}},
       {"name": "last", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 2}}]' > "$rules"
gcloud artifacts repositories set-cleanup-policies cloud-run-source-deploy --project "$project" --location "$region" --policy "$rules" --no-dry-run --quiet > /dev/null \
  || echo "The site is online, but the rule that deletes old images was not set."

echo
echo "The website is online: $(gcloud run services describe "$name" --project "$project" --region "$region" --format 'value(status.url)')"
