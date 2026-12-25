#!/usr/bin/env bash
# Put the site on Google Cloud Run. Run it from the repository's folder in Google Cloud Shell; deploy/README.md says how.
#
#   bash deploy/google.sh setup     once: what Google must switch on, and the three keys (you paste them, unseen)
#   bash deploy/google.sh deploy    build the site and start it. Nobody but you can reach it yet
#   bash deploy/google.sh try       ask it one question of each kind, as you
#   bash deploy/google.sh open      let anyone reach it
#   bash deploy/google.sh close     nobody but you again
#   bash deploy/google.sh status    its address, whether it is open, and its limits
set -euo pipefail
cd "$(dirname "$0")/.."

name=azriel
region=us-east5                      # Ohio, where the database is
keys=(DATABASE_URL GROQ_API_KEY AWS_BEARER_TOKEN_BEDROCK)
project=$(gcloud config get-value project 2> /dev/null || true)
if [ -z "$project" ] || [ "$project" = "(unset)" ]; then
  echo "Choose your project first:   gcloud config set project YOUR_PROJECT_ID"
  exit 1
fi
runs_as="$name-site@$project.iam.gserviceaccount.com"      # may read the three keys, and nothing else

address() { gcloud run services describe "$name" --region "$region" --format 'value(status.url)'; }
# A new identity takes a few seconds to be known everywhere.
again() { for _ in 1 2 3 4 5 6; do "$@" > /dev/null 2>&1 && return; sleep 5; done; "$@" > /dev/null; }

case "${1:-}" in
  setup)
    echo "Switching on what the site needs (about a minute) ..."
    gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com \
      secretmanager.googleapis.com
    # A new project's builder may not publish what it builds until it is told so.
    number=$(gcloud projects describe "$project" --format 'value(projectNumber)')
    again gcloud projects add-iam-policy-binding "$project" --condition None --role roles/cloudbuild.builds.builder \
      --member "serviceAccount:$number-compute@developer.gserviceaccount.com"
    gcloud iam service-accounts describe "$runs_as" > /dev/null 2>&1 \
      || gcloud iam service-accounts create "$name-site" --display-name "Azriel, as it runs"
    for key in "${keys[@]}"; do
      gcloud secrets describe "$key" > /dev/null 2>&1 || gcloud secrets create "$key" --replication-policy automatic
      if [ -n "$(gcloud secrets versions list "$key" --filter 'state=ENABLED' --format 'value(name)' --limit 1)" ]; then
        read -rp "$key is already stored. Paste a new one? [y/N] " answer
        [[ "$answer" == [yY]* ]] || { again gcloud secrets add-iam-policy-binding "$key" \
          --member "serviceAccount:$runs_as" --role roles/secretmanager.secretAccessor; continue; }
        gcloud secrets versions list "$key" --filter 'state=ENABLED' --format 'value(name)' \
          | xargs -r -n 1 gcloud secrets versions destroy --secret "$key" --quiet
      fi
      value=""
      while [ -z "$value" ]; do
        read -rsp "Paste $key, then press Enter (it is not shown): " value; echo
        value=$(printf %s "$value" | tr -d "\r\n\"' "); value=${value#"$key="}      # a whole line of .env will do
        if [ "$key" = DATABASE_URL ] && [[ -n "$value" && "$value" != postgres* ]]; then
          echo "  That does not start with postgres, so it is not the database's address. Try again."; value=""
        fi
      done
      printf %s "$value" | gcloud secrets versions add "$key" --data-file=- > /dev/null
      unset value
      again gcloud secrets add-iam-policy-binding "$key" --member "serviceAccount:$runs_as" \
        --role roles/secretmanager.secretAccessor
      echo "  $key is stored."
    done
    echo "Done. Next:   bash deploy/google.sh deploy"
    ;;

  deploy)
    secrets=$(printf ',%s=%s:latest' $(for key in "${keys[@]}"; do echo "$key" "$key"; done))
    # Built in Iowa: Google has let new accounts build in six regions, and Ohio is not one. Stored in Ohio, where it runs.
    gcloud artifacts repositories describe "$name" --location "$region" > /dev/null 2>&1 \
      || gcloud artifacts repositories create "$name" --repository-format docker --location "$region"
    image="$region-docker.pkg.dev/$project/$name/site:$(git rev-parse --short HEAD)"
    build() { gcloud builds submit . --tag "$image" --timeout 2400 --quiet "$@"; }       # seconds: it takes about 600
    build --region us-central1 \
      || { echo; echo "That did not work. Once more in a minute, wherever Google chooses ..."; sleep 60; build; }
    # One instance at most, and none while nobody asks: the limits in the database count for one site.
    gcloud run deploy "$name" --image "$image" --region "$region" --service-account "$runs_as" --set-secrets "${secrets:1}" \
      --cpu 1 --memory 1Gi --cpu-boost --min-instances 0 --max-instances 1 --concurrency 20 --timeout 300 --quiet
    # Google keeps 0.5 GB of images for free: the newest two are enough to go back one.
    policy=$(mktemp)
    echo '[{"name": "newest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 2}},
           {"name": "older", "action": {"type": "Delete"}, "condition": {"tagState": "any", "olderThan": "1d"}}]' > "$policy"
    gcloud artifacts repositories set-cleanup-policies "$name" --location "$region" --policy "$policy" \
      --no-dry-run > /dev/null || echo "(old images are not cleaned up yet: run this again later)"
    echo "Running at $(address), for you alone. Next:   bash deploy/google.sh try"
    ;;

  try)
    python3 deploy/try_site.py "$(address)" "$(gcloud auth print-identity-token)" || true
    echo; echo "Its own log of the last answers:"
    gcloud run services logs read "$name" --region "$region" --limit 200 2> /dev/null | grep -o 'answered in .*' | tail -8
    ;;

  open)
    gcloud run services update "$name" --region "$region" --no-invoker-iam-check --quiet
    echo "Anyone can now ask at $(address)"
    ;;

  close)
    gcloud run services update "$name" --region "$region" --invoker-iam-check --quiet
    echo "Only you can reach it now."
    ;;

  status)
    echo "Address: $(address)"
    code=$(curl -s -o /dev/null -w '%{http_code}' "$(address)/health" || true)
    [ "$code" = 200 ] && echo "Open to anyone." || echo "Closed: a stranger gets $code."
    gcloud run services describe "$name" --region "$region" \
      --format 'yaml(spec.template.spec.containers[0].env, spec.template.spec.containers[0].resources.limits)'
    ;;

  *) sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 1 ;;
esac
