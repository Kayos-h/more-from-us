# Deploying the full Humanizer on Oracle Cloud

The public site (`https://hle-more.vercel.app/humanizer/`) runs the **lite**
serverless build: stylometric detection (no neural classifier / perplexity) and
the deterministic **offline** rule-based rewrite. This compose stack runs the
**full** Veritas engine:

- ModernBERT detector (`models/detector-v3`, + optional `detector-v4`)
- GPT-2 perplexity and sentence-embedding QA signals
- `extractive` human-corpus mode (needs `training/data/extra_humans.jsonl` + `train.jsonl`)
- optional LLM `chain` / `gemini` / `groq` rewrite providers (`.env` keys)
- word-choice fallback (WordNet + `pattern_model.json`, `human_clf.joblib`)

## 1. VM requirements

- Oracle Cloud Always Free **VM.Standard.A1.Flex** (4 OCPU / 24 GB, Ubuntu 24.04 ARM64) — or any Docker host with 8+ GB RAM.
- Docker Engine + Compose plugin; ingress TCP 80 / 443 open in the OCI security list.
  ```bash
  curl -fsSL https://get.docker.com | sudo sh
  sudo usermod -aG docker ubuntu && newgrp docker
  ```

## 2. Copy the project and data

From your laptop:

```bash
rsync -av --exclude .git --exclude .vercel --exclude site ./hle-more/ ubuntu@<VM_IP>:~/hle-more/
# detector weights (~2.3 GB; from the Veritas workspace models/)
rsync -av ./models/detector-v3/ ubuntu@<VM_IP>:~/hle-more/deploy/oracle/models/detector-v3/
# human corpus for extractive mode (~45 MB)
rsync -av ./training/data/extra_humans.jsonl ./training/data/train.jsonl \
  ubuntu@<VM_IP>:~/hle-more/deploy/oracle/training-data/
```

## 3. Run

```bash
cd ~/hle-more/deploy/oracle
cp .env.example .env
nano .env                    # SITE_DOMAIN + optional GEMINI_API_KEY / GROQ_API_KEY
docker compose up -d --build
curl http://localhost/api/health
```

- `GET /` → Humanizer UI (Detect + Humanize).
- `GET /api/health` → `{"status":"ok","version":"0.1.0"}`.
- Point a DNS `A` record at the VM (e.g. `humanizer.hlenterprises.com.np`),
  set `SITE_DOMAIN`, and Caddy obtains TLS automatically.
- To send the More site's Humanizer button to this VM, change the
  `/humanizer/` links in `site/index.html` to the VM's domain (or proxy
  `/api/*` from Vercel to the VM).

Note: the earlier round-3 SFT/DPO human-writer experiments live in the original
Veritas workspace (`training/human_writer/`) and are independent of this server.
