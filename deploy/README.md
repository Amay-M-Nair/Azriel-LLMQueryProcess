# Putting the site online

One small program serves the page and the answers. It runs on **Render's free plan**, in Ohio, where the database is.
These are the owner's steps: about 20 minutes, most of it waiting.

## What it costs

- **Render:** nothing, with no end date. Render says it needs no card. **If it asks you for one, stop:** without a card it
  has nothing to charge. A site that passes a monthly limit is then paused until the next month.
- **AWS:** about half a cent of your credit a question. The site stops by itself at three limits:

  | Limit | Set to | Name |
  |---|---|---|
  | Questions a day, everyone together | 50 | `QUESTIONS_PER_DAY` |
  | Questions a day, one visitor | 15 | `QUESTIONS_PER_VISITOR` |
  | Dollars of credit, ever | 10 | `CREDIT_USD` |

- **Neon, Groq, GitHub:** their free plans.

A free site sleeps after 15 minutes without a visitor. The next one sees Render's waiting page for a minute or two.

## 0. Once, on your own PC

Done on 2026-12-25; running it again changes nothing. The limits are counted in a small table that must be in the database
first. Without it the site refuses every question. From the project's folder:

```powershell
cd server; ..\.venv\Scripts\python.exe -m db.migrate
```

## 1. Put it on Render

1. Sign up at https://dashboard.render.com/register.
2. Open https://render.com/deploy?repo=https://github.com/Amay-M-Nair/Azriel-LLMQueryProcess

   Render reads the settings from `render.yaml` and asks for three keys. They are in your own `.env` file. On your PC, in
   PowerShell in the project's folder, each of these copies one without showing it:

   ```powershell
   .\.venv\Scripts\python.exe -m dotenv get DATABASE_URL | Set-Clipboard
   ```

   ```powershell
   .\.venv\Scripts\python.exe -m dotenv get GROQ_API_KEY | Set-Clipboard
   ```

   ```powershell
   .\.venv\Scripts\python.exe -m dotenv get AWS_BEARER_TOKEN_BEDROCK | Set-Clipboard
   ```

3. Press the deploy button. **From then on the site is public**, with the limits above. Building it takes about 15 minutes.
4. Its address is at the top of its page at Render: `https://azriel.onrender.com`, or with a few more letters if that name
   is taken. Try it from your PC, with that address:

   ```powershell
   .\.venv\Scripts\python.exe deploy\try_site.py https://azriel.onrender.com
   ```

   This asks one question of each kind (about $0.04 of your credit) and checks the limits. Every line should start with `ok`.

## 2. New filings every day

GitHub looks for new filings each morning (`.github/workflows/refresh.yml`). It needs two secrets:

1. Open https://github.com/Amay-M-Nair/Azriel-LLMQueryProcess/settings/secrets/actions
2. Add `DATABASE_URL` and `SEC_USER_AGENT`. The commands above copy them too, with the right name in them.
3. To try it: **Actions**, **refresh**, **Run workflow**. With "dry run" ticked it only lists what is new.

## 3. A second lock on the AWS credit

In the AWS console, under **Billing and Cost Management**, **Budgets**, make a budget with an email alert at an amount you
are happy with. The site's own limit counts only its own questions.

## Later

All on the site's page at https://dashboard.render.com:

- **Change a limit, or replace a key:** **Environment**, add or edit the variable by its name above, then **Save and
  deploy**. Never set a limit to 0: `QUESTIONS_PER_DAY` at 0 switches all of them off.
- **Put a new version online:** **Manual Deploy**, **Deploy latest commit**. A push alone does not.
- **Take it offline:** **Settings**, at the bottom, suspend the service. It can be resumed there.
