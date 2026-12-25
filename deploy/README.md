# Putting the site online

One small program serves the page and the answers. It runs on **Google Cloud Run**, beside the database in Ohio, and is
switched off by Google whenever nobody is asking. These are the owner's steps: about 30 minutes, most of it waiting.

## What it costs

- **Google:** the free trial gives $300 for 90 days, and **nothing is billed during it**. It asks for a card to check who
  you are. When it ends the site stops, unless you press "Upgrade". **Do not press "Upgrade"** and Google cannot charge you.
- **AWS:** about half a cent of your credit a question. The site stops by itself at three limits:

  | Limit | Set to | Name |
  |---|---|---|
  | Questions a day, everyone together | 50 | `QUESTIONS_PER_DAY` |
  | Questions a day, one visitor | 15 | `QUESTIONS_PER_VISITOR` |
  | Dollars of credit, ever | 10 | `CREDIT_USD` |

- **Neon, Groq, GitHub:** their free plans.

## 0. Once, on your own PC

The limits are counted in a small table that must be in the database first. Without it the site refuses every question.
From the project's folder:

```powershell
cd server; ..\.venv\Scripts\python.exe -m db.migrate
```

It answers `applied 010_usage`, or that nothing is new. It adds one empty table and changes nothing else.

## 1. Put it on Google

1. Sign up at https://cloud.google.com/free with your Google account.
2. Make a project at https://console.cloud.google.com/projectcreate. Any name; note its **Project ID**.
3. Open https://shell.cloud.google.com. It is a terminal in your browser, with everything installed.
4. Paste these one at a time, with your own project ID in the second:

   ```bash
   git clone https://github.com/Amay-M-Nair/Azriel-LLMQueryProcess.git && cd Azriel-LLMQueryProcess
   ```

   ```bash
   gcloud config set project YOUR_PROJECT_ID
   ```

   ```bash
   bash deploy/google.sh setup
   ```

   It asks for three keys, one at a time. They are in your own `.env` file. On your PC, in PowerShell in the project's
   folder, each of these copies one without showing it. Paste it where Google asks (Ctrl+V, then Enter):

   ```powershell
   .\.venv\Scripts\python.exe -m dotenv get DATABASE_URL | Set-Clipboard
   ```

   ```powershell
   .\.venv\Scripts\python.exe -m dotenv get GROQ_API_KEY | Set-Clipboard
   ```

   ```powershell
   .\.venv\Scripts\python.exe -m dotenv get AWS_BEARER_TOKEN_BEDROCK | Set-Clipboard
   ```

   They are not shown as you paste them, and Google keeps them encrypted.

   ```bash
   bash deploy/google.sh deploy
   ```

   This builds the site (about 10 minutes the first time). Only you can reach it for now.

   ```bash
   bash deploy/google.sh try
   ```

   This asks one question of each kind and checks the limits. Every line should start with `ok`.

## 2. Open it to everyone

```bash
bash deploy/google.sh open
```

`bash deploy/google.sh close` shuts it again at once.

## 3. New filings every day

GitHub looks for new filings each morning (`.github/workflows/refresh.yml`). It needs two secrets:

1. Open https://github.com/Amay-M-Nair/Azriel-LLMQueryProcess/settings/secrets/actions
2. Add `DATABASE_URL` and `SEC_USER_AGENT`, copied from your `.env` file.
3. To try it: **Actions**, **refresh**, **Run workflow**. With "dry run" ticked it only lists what is new.

## 4. A second lock on the AWS credit

In the AWS console, under **Billing and Cost Management**, **Budgets**, make a budget with an email alert at an amount you
are happy with. The site's own limit counts only its own questions.

## Later

- **Change a limit:**
  `gcloud run services update azriel --region us-east5 --update-env-vars QUESTIONS_PER_DAY=30,CREDIT_USD=20`
- **Put a new version online:** `git pull`, then `bash deploy/google.sh deploy`. The limits you changed stay.
- **After the 90 days:** either upgrade (the site uses about a fifth of what Google gives away every month, but a card can
  then be charged), or move it to a host that asks for no card. The image is the same everywhere.
