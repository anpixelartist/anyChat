# Phase 10: Deploy and Serve (Weeks 25-26)

**Summary.** This phase takes the Phase 9 compose stack and the Phase 6 fine-tuned 2B model off your laptop and puts them on the public internet for $0. You write Terraform that creates an Oracle Cloud Always Free ARM VM with its network and firewall; a cloud-init file installs Docker; the same compose stack runs there with the fine-tuned model served on CPU by llama.cpp; Caddy (or a Cloudflare Tunnel) gives it HTTPS; GitHub Actions builds a multi-architecture image and the VM pulls and deploys it whenever `main` changes. You then serve the same fine-tuned model with vLLM on a free Kaggle GPU, benchmark it against llama.cpp on the Mac and on the Oracle CPU (tokens per second, p50/p95 latency, concurrency), and run the Phase 2 evaluation harness against it by changing server addresses, not code. The phase ends with the project's final technical report (architecture, score card across all phases, training results, speed comparison, lessons), published free on GitHub Pages, a 3-minute demo video, and resume bullets taken from your own measured numbers. Why it matters: a system nobody can reach is a notebook. Deployment forces you to confront the things the laptop hid (CPU-only inference speed, secrets, state, free-tier limits), and the benchmark gives you the "speed across Mac, free CPU VM and free GPU" table that makes the write-up credible.

---

## At a glance

**Time box: about 22 hours over 2 weeks** (10 h/week, with slack for the "capacity unavailable" lottery and Kaggle queueing).

| Step | What | Hours |
|---|---|---|
| 1 | Preflight: accounts, budget alerts, limit checks | 1.0 |
| 2 | Terraform fundamentals sandbox (no cloud) | 1.0 |
| 3 | Terraform: network module | 1.5 |
| 4 | Terraform: compute module + cloud-init, capacity workarounds | 2.0 |
| 5 | Per-role LLM addresses and backends (code + tests) | 1.5 |
| 6 | Serve the GGUF locally with llama.cpp; embedding parity | 1.5 |
| 7 | Run the stack on the VM | 2.0 |
| 8 | HTTPS: Caddy or Cloudflare Tunnel | 1.0 |
| 9 | Secrets handling | 0.5 |
| 10 | GitHub Actions CD (multi-arch build, GHCR, pull-based deploy) | 2.0 |
| 11 | Fallbacks: Hugging Face Space, tunnel from the Mac | 1.0 |
| 12 | Benchmark harness (`rag bench serve`) | 2.0 |
| 13 | vLLM on a Kaggle GPU | 1.5 |
| 14 | Run benchmarks and the quality-parity evaluation | 1.5 |
| 15 | Final technical report and GitHub Pages | 3.0 |
| 16 | Demo video | 1.0 |
| 17 | Resume and portfolio bullets | 0.5 |
| 18 | Teardown decision and cost check | 0.5 |

Total about 25 h if nothing goes wrong; steps 11, 16 and 17 are the ones to compress if you run short.

**Prerequisites (must exist from earlier phases):**
- Phase 9: the compose stack (API, worker, Postgres/pgvector or Qdrant, Redis, web UI; Langfuse is optional and too heavy for the VM), its Dockerfile, CI workflow, and compose profiles.
- Phase 6: the fine-tuned 2B model as (a) a merged Hugging Face-format directory and (b) a GGUF (Q4_K_M at least), plus the Phase 6 score table (base 4B, prompted 4B, fine-tuned 2B, 8B teacher). Both formats should be uploaded to a Hugging Face Hub model repo (public is simplest; private needs a token).
- Phase 2: the harness (`rag eval retrieval|run|compare`), `src/rag/stats.py` bootstrap code, MLflow with every earlier phase's runs.
- Phases 0-9 reports in `reports/` (they are the raw material for the final write-up).

**What you'll be able to explain afterwards:**
- What Terraform state is, why it must not be committed, and what `plan` vs `apply` does.
- How a VM, VCN, subnet, route table, internet gateway and security list fit together, and why SSH is restricted to your IP.
- Why CPU inference of a 2B model is slow and which part (prefill vs decode) is the bottleneck.
- How a pull-based deploy works, why it needs no inbound SSH, and how it rolls back.
- How secrets get to a server without ever entering git or Terraform state.
- Why vLLM beats llama.cpp under concurrency (continuous batching, PagedAttention) and when it doesn't matter.
- How to benchmark an LLM server honestly: TTFT, decode tokens/s, percentile latency, concurrency, warm-up, network noise.
- How the same eval harness can grade two serving stacks, and what a quantization-induced quality change looks like with a confidence interval.
- What your whole project achieved, in numbers, in one page.

**What runs overnight:** nothing is required. Optional: the quality-parity `rag eval run` against the Kaggle vLLM server (about one Kaggle session) and the full benchmark sweep on the Oracle VM can run unattended. Keep `caffeinate -i` on the Mac if the Mac is the client.

---

## Concepts primer

### 1. Infrastructure as code and Terraform
A cloud console is clicks; clicks can't be reviewed, repeated or undone cleanly. Terraform lets you describe infrastructure in `.tf` files and reconcile reality to match.

- **Provider:** a plugin that talks to one API (`oracle/oci`, `hashicorp/random`). Downloaded by `terraform init`.
- **Resource:** a thing to create (`oci_core_vcn`). **Data source:** a thing to look up (`oci_core_images` to find the Ubuntu ARM image id).
- **Variables / outputs:** inputs (compartment id, SSH key, CPU count) and results (public IP). `terraform.tfvars` holds your values and is git-ignored if it has anything private.
- **State:** a JSON file (`terraform.tfstate`) mapping your resource names to real ids and attributes. Terraform diffs desired config vs state vs reality. **State can contain secrets** (private keys, passwords) in plain text, so it is never committed. Lose the state and Terraform forgets what it created (you can re-import, but it hurts). Remote state (an object-storage bucket) is the team answer; for one learner, a local state file in a git-ignored folder, backed up to a private place, is acceptable.
- **`plan`** shows the diff without changing anything. **`apply`** executes it. **`destroy`** deletes everything in state. Always read the plan: a changed immutable attribute shows as "must be replaced" (destroy then create), which for a VM means losing its disk.
- **Modules:** a folder of `.tf` files called with inputs; you will write `network` and `compute`.
- **Terraform vs OpenTofu:** OpenTofu is the open-source fork with the same syntax. Either works; this guide says `terraform`. check: `terraform version` and the licence you're comfortable with; `tofu` is a drop-in replacement for these exercises.

Worked example of reading a plan:
```text
  # oci_core_instance.vm must be replaced
-/+ resource "oci_core_instance" "vm" {
      ~ shape_config { ~ memory_in_gbs = 12 -> 6 }   # forces replacement
```
Meaning: changing this value destroys and recreates the VM. You would catch it in `plan`, not after `apply`.

### 2. Oracle Cloud networking in one picture
```text
Internet ── Internet Gateway ── Route table (0.0.0.0/0 -> IGW) ── Subnet (public) ── VM (VNIC, public IP)
                                         Security list on the subnet: which ports are allowed in
                                         Inside the VM: Ubuntu's own iptables rules ALSO filter traffic
```
Three filters must all agree for a port to be reachable: the cloud security list (or network security group), the VM's local firewall, and the process listening. On Oracle's Ubuntu images the local `iptables` rules block everything but SSH by default; this is the number one reason "I opened port 443 and it still times out". Cloud-init fixes it.

### 3. Always Free limits and the "capacity" problem
Reported state (verify, do not trust this guide): Oracle's Always Free Ampere A1 allowance is documented as 1,500 OCPU-hours and 9,000 GB-hours a month, which equals **2 OCPUs and 12 GB** running all month, down from 4 OCPUs and 24 GB; reports date the change to mid-2026 and some accounts had instances disabled afterwards. Boot volumes share about 200 GB total across instances. **check:** the Oracle "Always Free Resources" docs page and your own console (Governance -> Limits, Quotas and Usage; filter service "Compute", look for `standard-a1-core-count` and `standard-a1-memory-count` for the Always Free tier). Plan for 2 OCPU / 12 GB; if you see more, don't build on it.

- **Card required:** Oracle asks for a credit/debit card to verify identity. Always Free resources don't charge. Still set a budget alert (step 1) so a mistake pages you instead of billing you.
- **Out of capacity:** creating A1 instances often fails with "Out of host capacity" because free ARM capacity in a region is oversubscribed. Your home region is fixed at signup. Workarounds, in order: retry later (early morning in the region's time), try another availability domain (if the region has several), try a smaller shape (1 OCPU / 6 GB, then resize up), retry automatically with a loop script, and as a last resort upgrade the account to Pay As You Go, which people report improves capacity; free-tier resources stay free but anything over the free limits bills, which is why the budget alert is non-negotiable. Upgrading is your call; the project's $10 reserve is the ceiling.
- **Idle reclamation:** Oracle may reclaim Always Free compute it considers idle. check: the current wording in the Always Free docs (CPU/network/memory utilisation thresholds over 7 days). A running API with a health-check timer is usually not idle, but know the rule.

### 4. Why CPU inference of a 2B model is slow, with numbers to expect
LLM inference has two phases:
- **Prefill:** process the whole prompt in parallel. Compute-bound. Cost grows with prompt length. Your RAG prompt is about 5 chunks x 512 tokens + question + instructions, roughly 3,000 tokens.
- **Decode:** generate one token at a time. Memory-bandwidth-bound: each token reads all weights once. A 2B model at Q4_K_M is about 1.3 GB, so a machine with B GB/s of usable bandwidth decodes at most about B / 1.3 tokens/s.

Worked estimate (a plan, not a result): if 2 Ampere cores get roughly 10-20 GB/s usable, decode is at best 8-15 tokens/s; prefill on 2 ARM cores might run tens of tokens/s, so a 3,000-token prompt can take about a minute before the first token. **Mark every such number "measure"**; step 14 replaces the guesses. This shows why the interesting engineering levers are prompt length (`top_n`), prefix caching, streaming to the UI so users see tokens early, and the quant level, not just "buy a bigger CPU".

### 5. Serving engines and why vLLM differs
- **llama.cpp (`llama-server`)**: C++ runtime for GGUF files, runs on CPU and Metal; good single-stream performance; supports N parallel slots with continuous batching, but its design target is edge use.
- **Ollama**: a wrapper around llama.cpp with model management and an OpenAI-compatible API; what you've used all project.
- **vLLM**: Python/CUDA server for Hugging Face weights. **PagedAttention** stores the KV cache in fixed-size blocks like OS memory pages, so memory isn't wasted on padding and many sequences fit; **continuous batching** adds new requests to the running batch at every decode step instead of waiting for a batch to finish. Result: throughput scales with concurrency, which is what a multi-user server needs. At concurrency 1 the gap is small; at 8-32 it is large.
- All three expose the OpenAI-compatible `/v1/chat/completions` (and often `/v1/embeddings`). That is why the codebase only needs different base URLs, model names, and a per-backend way to switch thinking off.

### 6. Honest LLM benchmarking
Definitions (per request, streaming on):
- **TTFT** (time to first token): request sent to first content chunk. Dominated by prefill (+ network).
- **Decode speed** = (completion_tokens - 1) / (t_last - t_first). Per-request tokens/s the user experiences.
- **End-to-end latency** = t_last - t_sent.
- **Aggregate throughput** at concurrency C = total completion tokens / wall time of the whole run, with C requests in flight.
- **p50/p95:** median and 95th percentile across requests. p95 of 20 samples is basically the second-worst request; use at least 40-64 requests per cell.
- **Warm-up:** discard the first 2-3 requests (model load, caches, JIT).
- **Network:** a benchmark from the Mac to Oracle or Kaggle adds round-trip time; measure RTT separately and also run the benchmark on the server itself.
- **Thermals:** the Air is fanless; repeat the first cell at the end and report drift.
- **Same workload everywhere:** same prompts (real RAG prompts), same `max_tokens`, temperature 0.

Tiny worked example: 3 requests, completion tokens 100/120/90, decode durations 10/12/9 s, all concurrent over a 14 s wall run. Per-request decode speed about 10 tok/s each; aggregate throughput = 310/14 = 22 tok/s. Higher aggregate with the same per-request speed is the whole point of batching.

### 7. Pull-based vs push-based deployment
- **Push (SSH):** the CI runner SSHes into the VM and runs the update. Needs inbound port 22 reachable from GitHub's changing IP ranges, so you'd have to open SSH to the world (bad) or use a tunnel/VPN.
- **Pull:** the VM periodically checks whether `main` has a new commit whose image exists in GHCR, then updates itself. No inbound access, no stored SSH key in CI. Cost: a delay of one polling interval. This guide's primary design is pull-based; the SSH variant is described as an exercise.

### 8. Secrets
A secret is anything that grants access (DB passwords, API tokens, tunnel tokens, deploy keys). Rules: never in git, never in Terraform variables or state (state is plain text), never baked into images, never in cloud-init (user data is readable from the instance metadata service). Put them in a root-only file on the VM (`/opt/rag/.env`, mode 600) created at first boot (generated, e.g. `openssl rand -hex 24`) or copied once over SSH; CI secrets live in GitHub's encrypted secrets. Rotate by editing the file and restarting.

---

## Steps

Conventions: new infra code lives in `infra/` (Terraform), VM-side deploy files in `deploy/`, workflows in `.github/workflows/`, benchmark code in `src/rag/bench/`, report sources in `site/`, results in `reports/phase10.md` and MLflow experiment `rag-deploy`.

Proposed layout:
```text
infra/
├── README.md
├── main.tf, variables.tf, outputs.tf, versions.tf, terraform.tfvars.example
├── modules/network/{main,variables,outputs}.tf
├── modules/compute/{main,variables,outputs}.tf, cloud-init.yaml.tftpl
└── scripts/retry_apply.sh
deploy/
├── compose.oracle.yml            override file for the VM
├── Caddyfile
├── pull-deploy.sh, rag-deploy.service, rag-deploy.timer
└── env.example
.github/workflows/{ci.yml (exists), deploy.yml, pages.yml}
src/rag/bench/{__init__,workload,client,metrics,report}.py
configs/{prod_ft2b_q4.yaml, vllm_ft2b_fp16.yaml}
scripts/{kaggle_vllm.ipynb or kaggle_vllm.py, make_report_figures.py}
site/  (report sources)
```
Git-ignore: `infra/**/.terraform/`, `*.tfstate*`, `*.tfvars` (keep `*.tfvars.example`), `.env`, `*.pem`, `site/_site/`.

---

### Step 1. Preflight: accounts, budget alerts, limits

- **Goal:** everything that can block you later is checked on day one.
- **Why:** account approval and capacity are the two things you can't speed up by working harder; start the clock early.
- **Mode:** `YOU WRITE` (your own checklist, no code).
- **Files:** `notes/phase10-preflight.md`.
- **Instructions:**
  1. Oracle Cloud: create the account (card verification), note the **home region** (cannot change). Create a compartment `rag` (or use root). Record tenancy OCID, user OCID, compartment OCID, region.
  2. Create an API signing key (console: Profile -> API keys -> Add), save the private key to `~/.oci/oci_api_key.pem` with `chmod 600`, and the config snippet to `~/.oci/config`. Never copy that file into the repo.
  3. **Budget alert:** Billing -> Budgets: create a budget of $1 on the tenancy with an alert at 1% actual spend sent to your email. Do this even though Always Free is free.
  4. Read your **limits**: record the Ampere A1 core and memory limits you actually see. Compare to "2 OCPU / 12 GB". If different, write the number in the note and size the VM from your number.
  5. Install tools: `brew install terraform` (or `opentofu`), `brew install llama.cpp`, `brew install cloudflared` (only needed for the tunnel options), `gh auth status` working. `ssh-keygen -t ed25519 -f ~/.ssh/rag_oracle -C rag-oracle` (a dedicated key).
  6. GitHub: repo public (free Actions minutes, free Pages, free GHCR public packages). check: GitHub's current free-tier terms for public repos and packages.
  7. Kaggle: account phone-verified (needed for GPU and Internet toggles). Confirm you can start a notebook with **GPU T4 x2** (or P100) and **Internet on**; note your weekly GPU quota. Hugging Face: account, and a **read** token if your model repo is private.
  8. Cloudflare: account (free). A domain is optional (see step 8).
- **Hints for the tutor:** Explain why the budget alert exists when the tier is free (a mis-sized resource or an accidental PAYG upgrade). Ask: "Which of these steps can't be sped up with more effort?" (account approval, capacity, Kaggle quota).
- **Acceptance check:** `terraform version` prints; `ls -l ~/.oci/oci_api_key.pem` shows `-rw-------`; the note lists tenancy/compartment OCIDs (not the key), the observed A1 limits, and a screenshot or text confirming the budget alert exists.
- **Common pitfalls:** Putting the OCI private key under the repo directory and committing it. Choosing a home region with low ARM capacity (can't be changed; just plan for retries). Using Always Free-ineligible shapes (the x86 `VM.Standard.E2.1.Micro` is a separate, small Always Free shape; don't confuse it with A1).

---

### Step 2. Terraform fundamentals sandbox

- **Goal:** learn init/plan/apply/state/variables/outputs on providers that cost nothing and need no account.
- **Why:** making state mistakes on a real VM costs hours; making them on a `random_pet` costs seconds.
- **Mode:** `YOU WRITE`.
- **Files:** `infra/sandbox/main.tf` (delete or keep git-ignored after the step).
- **Instructions:** Use the `hashicorp/random` and `hashicorp/local` providers. Write a config with: a `variable "name_prefix"` (string, default), a `random_pet` resource, a `local_file` that writes `${var.name_prefix}-${random_pet.x.id}.txt`, and an `output` of the filename. Then run, in order, and observe each:
  ```bash
  terraform init
  terraform fmt && terraform validate
  terraform plan -out=tf.plan
  terraform apply tf.plan
  terraform state list && terraform state show random_pet.x
  terraform output
  # change the variable -> plan: which resources change, which are replaced?
  terraform plan -var name_prefix=other
  rm -rf .terraform && terraform init     # state survives, providers re-download
  terraform destroy
  ```
  Open `terraform.tfstate` and find the generated value in plain text. Delete `terraform.tfstate` (copy first), run `plan`, and read what Terraform thinks now.
- **Hints for the tutor:** Make the learner predict the plan before running it each time. Misconceptions: "`.terraform/` is state" (it's the provider cache; state is `terraform.tfstate`), "apply re-reads my files only" (it also refreshes real-world state). Check question: "What happens if two people run apply from two laptops with local state?"
- **Acceptance check:** you can say, without looking, what changed and why for the `-var name_prefix=other` plan (the `local_file` is replaced; `random_pet` is untouched), and after deleting the state file `plan` wants to create everything again.
- **Common pitfalls:** Running `destroy` in the wrong directory. Committing a `.tfstate`. Forgetting `terraform fmt` (CI can enforce it later).

---

### Step 3. Terraform: network module

- **Goal:** a VCN with a public subnet, internet gateway, route table and a security list that allows only what you need.
- **Why:** the network is the part where mistakes are security holes. You write it so you understand every rule.
- **Mode:** `YOU WRITE`.
- **Files:** `infra/versions.tf`, `infra/variables.tf`, `infra/main.tf`, `infra/outputs.tf`, `infra/modules/network/*.tf`, `infra/terraform.tfvars.example`.
- **Instructions:**
  1. `versions.tf`: `required_providers { oci = { source = "oracle/oci", version = "~> X" } }`. check: current provider version on the Terraform Registry (`registry.terraform.io/providers/oracle/oci`); pin a version you have verified works and commit `.terraform.lock.hcl`.
  2. Provider block uses the config file profile (`config_file_profile = "DEFAULT"`, `region = var.region`), not keys in `.tf` files.
  3. Module `network` inputs: `compartment_ocid`, `vcn_cidr` (default `10.0.0.0/16`), `subnet_cidr` (`10.0.1.0/24`), `ssh_allowed_cidr` (**no default**; forces you to supply `<your-ip>/32`), `open_web_ports` (bool). Resources: `oci_core_vcn`, `oci_core_internet_gateway`, `oci_core_route_table` (0.0.0.0/0 -> IGW), `oci_core_security_list`, `oci_core_subnet` (public, uses the route table and security list).
  4. Security list rules. **Ingress:** TCP 22 from `ssh_allowed_cidr`; TCP 80 and 443 from `0.0.0.0/0` only when `open_web_ports` (Caddy path); ICMP type 3 code 4 (path MTU discovery) from anywhere. **Egress:** all, to `0.0.0.0/0` (the VM must reach GHCR, Hugging Face, apt).
  5. Outputs: `subnet_id`, `vcn_id`.
  6. `terraform.tfvars.example` documents every variable; your real `terraform.tfvars` is git-ignored. Find your IP with `curl -s https://ifconfig.me`; note it changes (home ISPs); document how to update the variable and re-apply.
  7. Run `terraform plan`. Read every resource. Don't apply yet if you want to apply network and compute together; applying the network alone is also fine (it costs nothing).
- **Hints for the tutor:** Ask the learner to draw the packet path from their laptop to port 443. Explain stateful security lists (return traffic is automatically allowed for allowed ingress). Check: "Why is allowing 22 from 0.0.0.0/0 a bad idea even with key-only auth?" (log noise, brute force, zero-day exposure).
- **Acceptance check:** `terraform validate` passes; `terraform plan` shows exactly 5 resources to add (VCN, IGW, route table, security list, subnet) and no errors; `grep -R "0.0.0.0/0" infra/modules/network` shows only the web ports, the route, and egress.
- **Common pitfalls:** Forgetting the route table association (subnet has no internet). Using a private subnet by mistake (no public IP possible). Stating `protocol = "6"` is TCP (OCI uses protocol numbers as strings: 6 TCP, 1 ICMP, 17 UDP). Overly broad CIDR for SSH. An IP change locking you out: keep the console's serial/Cloud Shell as backup.

---

### Step 4. Terraform: compute module, cloud-init, capacity workarounds

- **Goal:** `terraform apply` yields a reachable Ubuntu ARM VM with Docker installed and the local firewall opened.
- **Why:** this is the actual deployment target; cloud-init makes it reproducible (destroy and recreate in minutes).
- **Mode:** the Terraform module is `YOU WRITE`; `cloud-init.yaml.tftpl` is `AI MAY WRITE` (spec below).
- **Files:** `infra/modules/compute/{main,variables,outputs}.tf`, `infra/modules/compute/cloud-init.yaml.tftpl`, `infra/scripts/retry_apply.sh`.
- **Instructions:**
  1. Module inputs: `compartment_ocid`, `subnet_id`, `ssh_public_key` (the contents of `~/.ssh/rag_oracle.pub`), `shape` (default `VM.Standard.A1.Flex`), `ocpus` (default 2), `memory_gb` (default 12), `boot_volume_gb` (default 100; stays under the shared 200 GB), `availability_domain_index` (default 0), `repo_url`.
  2. Data sources: `oci_identity_availability_domains` and `oci_core_images` filtered to `operating_system = "Canonical Ubuntu"`, a current LTS `operating_system_version`, and `shape = var.shape`, sorted newest first. check: the Ubuntu LTS version currently offered for A1 in your region (`oci compute image list` or the console image list).
  3. `oci_core_instance`: `shape_config { ocpus, memory_in_gbs }`, `source_details` with the image id and `boot_volume_size_in_gbs`, `create_vnic_details { subnet_id, assign_public_ip = true }`, `metadata = { ssh_authorized_keys = ..., user_data = base64encode(templatefile("cloud-init.yaml.tftpl", {...})) }`. Add `lifecycle { ignore_changes = [source_details[0].source_id] }` so a newer image id doesn't force a replacement.
  4. Outputs: `public_ip`, `ssh_command` (`ssh -i ~/.ssh/rag_oracle ubuntu@<ip>`).
  5. **cloud-init spec (AI may write):** package update; install `docker.io` or Docker's apt repo packages plus the compose plugin, `git`, `curl`, `jq`, `unzip`; add user `ubuntu` to the `docker` group; enable docker at boot; create `/opt/rag` owned by `ubuntu`; **open the local firewall**: insert iptables ACCEPT rules for TCP 80 and 443 before the default REJECT rule and persist them (`netfilter-persistent save`); create a 4 GB swap file as a safety net; install the `cloudflared` package only if the tunnel option is chosen (template flag); clone the repo into `/opt/rag/app`; write nothing secret. Log to `/var/log/cloud-init-output.log`.
  6. Apply the network and compute together: `terraform plan -out tf.plan && terraform apply tf.plan`.
  7. **If you get "Out of host capacity":** run `infra/scripts/retry_apply.sh`: a loop that runs `terraform apply -auto-approve` every 2-5 minutes (with `caffeinate -i`), logs each attempt, and exits on success. Escalation order: try `availability_domain_index = 1,2` if the region has several; reduce to `ocpus=1, memory_gb=6`, then resize later (a flex shape can be resized with a reboot); retry at off-peak hours; only then consider Pay As You Go. Keep a note of how many attempts it took; it belongs in the lessons section.
  8. Verify: `ssh -i ~/.ssh/rag_oracle ubuntu@$(terraform output -raw public_ip)`; `cloud-init status --wait`; `docker run --rm hello-world`; `uname -m` shows `aarch64`; `nproc` and `free -h` match your sizing.
- **Hints for the tutor:** Explain `templatefile`, `lifecycle.ignore_changes`, why user_data isn't secret. Explain why ARM matters: every image must have an `arm64` variant (hence step 10's multi-arch build). Check: "What does `terraform destroy` followed by `apply` give you that a hand-configured VM doesn't?"
- **Acceptance check:** `terraform apply` ends with the outputs; SSH works from your IP and (test it) **fails** from a phone hotspot; `docker run --rm hello-world` prints its greeting; `sudo iptables -L INPUT -n --line-numbers` shows ACCEPT for 80 and 443 above any REJECT; a second `terraform plan` says "No changes".
- **Common pitfalls:** Image id changes forcing replacement (hence ignore_changes). Boot volume below the image minimum. Wrong user name (Ubuntu images use `ubuntu`, Oracle Linux uses `opc`). Cloud-init YAML indentation errors: check `/var/log/cloud-init.log` (`cloud-init schema --system`). Opening ports only in the security list and forgetting iptables. Assuming "Out of capacity" is a bug in your Terraform.

---

### Step 5. Per-role LLM addresses and backends (code change)

- **Goal:** the answer model, embedder and judge can each live at a different server address and be a different server type, with no code changes elsewhere.
- **Why:** design goal G4. Production needs the answer model on the VM's llama.cpp (chat on one port, embeddings on another); the benchmark needs the answer model on Kaggle's vLLM while the Mac still serves the judge and embedder. vLLM and llama.cpp each serve one model per process, which breaks the "one base URL" assumption.
- **Mode:** `YOU WRITE`.
- **Files:** `src/rag/settings.py`, `src/rag/llm.py`, `.env.example`, `tests/test_llm_roles.py`, `docs/serving.md`.
- **Design (implement this):**
  - Roles: `answer`, `embed`, `judge`, `qgen` (question generation, teacher). Each role resolves `(base_url, api_key, backend)`.
  - Environment variables (all optional except the default): `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_BACKEND` (`ollama` | `vllm` | `llamacpp` | `generic`; default `ollama`), then per-role overrides `ANSWER_BASE_URL`, `ANSWER_API_KEY`, `ANSWER_BACKEND`, `EMBED_*`, `JUDGE_*`, `QGEN_*`. A role falls back to the default variable if its own is unset. Nothing about model names goes in env (they stay in the YAML config, so they remain part of the config hash).
  - API: `LLMClient.for_role(role, settings) -> LLMClient`; existing code calls `client.chat(...)` unchanged. The pipeline's generator calls `for_role("answer")`, the embedder `for_role("embed")`, graders `for_role("judge")`.
  - Backend table (the **thinking-off** switch differs per backend; your Phase 0 mechanism for Ollama stays the `ollama` case):

    | Backend | How thinking is turned off | Notes |
    |---|---|---|
    | `ollama` | the Phase 0 mechanism | unchanged |
    | `vllm` | request field `chat_template_kwargs: {"enable_thinking": false}` via `extra_body` | check: vLLM docs for your version; Qwen's chat template honours `enable_thinking` |
    | `llamacpp` | server flag when starting `llama-server` (see step 6), plus the same request field if your build supports it | check: `llama-server --help` for `--jinja` and chat-template kwargs / reasoning options |
    | `generic` | none (rely on stripping `<think>` blocks) | always strip regardless |
  - Stripping `<think>…</think>` stays on for every backend.
  - `json_schema` (structured outputs) differs: Ollama and vLLM accept `response_format` json_schema; llama.cpp supports a grammar/JSON-schema option. Judge calls stay on the Mac's Ollama in this phase, so only verify the answer role for these backends; note any gap in `docs/serving.md`.
  - Logging: on startup the CLI prints one line per role: `answer -> https://... (vllm)`, with the API key masked, so a run can't silently hit the wrong server.
  - The MLflow run logs the resolved base URL host and backend per role as parameters (never the key).
- **Hints for the tutor:** The learner designs `RoleEndpoint` (a small frozen dataclass or pydantic model) and the fallback rule; the AI reviews. Misconception: "just point `LLM_BASE_URL` at vLLM" fails because vLLM won't serve the embedder and judge from the same process. Check question: "Why must the model alias be in the config YAML and not in `.env`?"
- **Acceptance check:** `uv run pytest tests/test_llm_roles.py -q` passes with tests for: fallback to default; per-role override; each backend produces the right request body for thinking off (assert on the kwargs passed to a fake `openai` client); key masking in the startup log. `uv run rag chat "hi"` still works unchanged against Ollama. `uv run pytest -q` (all earlier tests) still passes.
- **Common pitfalls:** Reading env at import time so tests can't override it. Leaking keys into MLflow params or logs. Forgetting the OpenAI client appends `/chat/completions` to base URLs that end in `/v1` (the URL must include `/v1`). A tunnel URL has no `/v1` suffix until you add it.

---

### Step 6. Serve the fine-tuned GGUF with llama.cpp locally; embedding parity

- **Goal:** know exactly how the model is served in production, and prove the production embedder returns the same vectors as the one that built your index.
- **Why:** you'll run two llama.cpp servers on the VM (chat and embeddings); you must verify them on the Mac first where debugging is cheap. A changed embedder silently ruins retrieval.
- **Mode:** `AI MAY WRITE` for the launch scripts; `YOU WRITE` for the parity check.
- **Files:** `deploy/serve-chat.sh`, `deploy/serve-embed.sh`, `src/rag/bench/embed_parity.py` (or a script in `scripts/`), `docs/serving.md`.
- **Instructions:**
  1. Download the fine-tuned GGUF from your Hub repo: `hf download <user>/<repo> <file>.gguf --local-dir models/` (check: the current CLI name; older versions use `huggingface-cli download`). `models/` is git-ignored.
  2. Chat server (spec, flags to verify with `llama-server --help`):
     ```bash
     llama-server -m models/rag-2b-ft-q4_k_m.gguf --host 127.0.0.1 --port 8080 \
       -c 8192 -np 1 --alias rag-2b-ft-q4 --jinja   # thinking-off option: check --help
     ```
     `-c` is total context shared across `-np` parallel slots (each slot gets `-c / -np`), so serving 4 concurrent users with 8192 tokens each needs `-c 32768`. On the VM add `-t 2` (threads = physical cores, not more). check: whether your build wants `--flash-attn` and which cache-type options exist.
  3. Embedding server: download the nomic embed GGUF (an F16 file, to match Ollama's `nomic-embed-text`, check: the model's Hub repo and licence) and run `llama-server -m nomic-embed-text-v1.5.f16.gguf --embeddings --port 8081 --alias nomic-embed-text` (check: the pooling flag the model needs, e.g. `--pooling mean`).
  4. Point the project at them: `ANSWER_BASE_URL=http://127.0.0.1:8080/v1 ANSWER_BACKEND=llamacpp`, then `uv run rag ask --config configs/prod_ft2b_q4.yaml "..."` (create the config by copying your best Phase 9 retrieval config and setting `generator.model: rag-2b-ft-q4`). Confirm the answer has citations and no `<think>` text.
  5. **Embedding parity check (YOU WRITE):** embed 200 chunks and 50 questions (with the `search_document: ` / `search_query: ` prefixes the `Embedder` adds) with Ollama and with llama.cpp. Report: mean and minimum cosine similarity between the two vectors for the same text; then run `rag eval retrieval` twice, once with an index built by Ollama embeddings and queries embedded by llama.cpp, and compare recall@5 to the all-Ollama baseline with `rag eval compare`.
  6. Decision rule: mean cosine >= 0.99 and the recall@5 difference is "no clear difference" -> use the llama.cpp embedder in production. Otherwise run the embedder in the app image (sentence-transformers or Ollama in a container) and note the memory cost.
  7. If your Phase 5 fine-tuned embedder is your production embedder, it is probably an in-process sentence-transformers model: skip llama.cpp for embeddings, and measure that image's size and the query-embedding latency on the VM CPU (step 14).
- **Hints for the tutor:** Explain slots/`-np` and why `-c` divides. Explain why prefixes matter for nomic. Check: "Why compare retrieval metrics and not only cosine similarity?" (a high mean can hide a few badly-shifted vectors; the metric is what the system cares about).
- **Acceptance check:** `curl -s localhost:8080/v1/models | jq` lists `rag-2b-ft-q4`; `rag ask` returns a cited answer through `ANSWER_BASE_URL`; the parity script prints mean/min cosine and the `rag eval compare` verdict. Record all three numbers.
- **Common pitfalls:** Wrong pooling for the embedder (vectors look plausible but retrieval collapses). Forgetting that llama.cpp truncates or errors on prompts longer than `-c / -np`. Mismatched alias vs `generator.model` in the config (404 model not found). Default thinking behaviour of the chat template re-enabling `<think>` (stripping masks it but wastes tokens: check `completion_tokens`).

---

### Step 7. Run the stack on the VM

- **Goal:** the Phase 9 compose stack plus the two model servers run on the VM, reachable only from localhost for now.
- **Why:** this is the first time the system runs on a Linux ARM box with no Metal and little RAM; resource budgeting is the lesson.
- **Mode:** `AI MAY WRITE` the compose override and systemd units; `YOU WRITE` the memory budget table and the data-shipping plan.
- **Files:** `deploy/compose.oracle.yml`, `deploy/env.example`, `deploy/rag-models.service` (or model containers), `notes/vm-budget.md`.
- **Instructions:**
  1. **Memory budget (YOU WRITE, before starting anything).** Make a table for the 12 GB VM (or yours): chat model 1.3 GB weights + KV cache for `-c` tokens; embedder 0.3 GB; Postgres; Redis; API; worker; web; Caddy; OS and page cache; headroom >= 1.5 GB. Decide what is **off** in production (Langfuse's multi-service stack, MLflow, Locust). Fill the table with measured `docker stats` numbers after startup.
  2. `deploy/compose.oracle.yml` is an override file applied on top of the Phase 9 compose: `docker compose -f docker-compose.yml -f deploy/compose.oracle.yml --profile prod up -d`. It must: set `mem_limit` per service; remove published ports except Caddy's 80/443 (everything else on the internal network); set `restart: unless-stopped`; add healthchecks; set the API's environment `ANSWER_BASE_URL=http://host.docker.internal:8080/v1` (use `extra_hosts: ["host.docker.internal:host-gateway"]`) or run the model servers as compose services (preferred: official llama.cpp server image for arm64, check: the image name/tags in the llama.cpp repo's container registry) with the GGUF mounted read-only from `/opt/rag/models`.
  3. Fetch the model into `/opt/rag/models` on the VM with the Hub CLI (public repo: no token). Do **not** bake the GGUF into any image.
  4. **Data shipping:** the VM needs the corpus, the index, and the app DB schema. Plan: `rag download` on the VM (hash-verified, so it reproduces the corpus) then `rag ingest`; for the index prefer shipping a prebuilt dump over rebuilding with a CPU-only embedder: `pg_dump`/restore of the vector tables (or the Qdrant snapshot) via `scp` over SSH. Record sizes and times. Use the same embedder as step 6's decision.
  5. Bring it up in order: DB, Redis, model servers, API, worker, web. Check `docker compose ps`, `docker stats --no-stream`, then run a request from the VM itself: `curl -s localhost:<api-port>/health` and one real question through the API. Time it: this is your first real "time to first token on a free CPU" number (not yet rigorous).
  6. Reduce prompt size if the first answer takes too long: `generator.top_n: 5 -> 3` in a new config; re-evaluate with `rag eval run` before accepting (rule 1: measured, not assumed). Streaming to the UI must be on.
- **Hints for the tutor:** Ask the learner to predict each service's RAM before measuring. Explain `mem_limit` and OOM killer behaviour (a container killed by OOM looks like a random crash; `dmesg | grep -i oom`). Check: "Which services hold state and need volumes, and where do those volumes live relative to the boot volume?"
- **Acceptance check:** On the VM, `docker compose ps` shows all services healthy; `free -h` shows available memory above 1.5 GB under idle; `curl` of a real question returns an answer with a `[paper, page]` citation; `notes/vm-budget.md` has predicted vs measured memory per service.
- **Common pitfalls:** Pulling an image with no arm64 variant (exec format error): fix by building multi-arch in step 10 or choosing arm64-ready third-party images. Running out of RAM during pgvector index build (`maintenance_work_mem`). Using a Mac path in a volume. Leaving the DB port published to the internet (the security list helps; don't rely on it alone). A model server started with `-np 4` but `-c 8192` leaving 2048 tokens per slot, and silent truncation.

---

### Step 8. HTTPS: Caddy or a Cloudflare Tunnel

- **Goal:** the public URL is `https://...` with a valid certificate.
- **Why:** browsers, API clients and your demo video all need valid HTTPS; certificates are also a good small lesson in ACME/DNS.
- **Mode:** `AI MAY WRITE` (Caddyfile, tunnel service); `YOU WRITE` the choice and its written justification.
- **Files:** `deploy/Caddyfile`, compose service `caddy`, or `deploy/cloudflared.service`.
- **Option A, Caddy with an automatic Let's Encrypt certificate (needs ports 80/443 open, `open_web_ports = true`).** You need a hostname pointing at the VM's IP. Free options without buying a domain: `<ip-with-dashes>.sslip.io` (a wildcard DNS service that resolves to the IP in its name; check: current availability and Let's Encrypt rate limits for shared domains), or a free DuckDNS subdomain. Caddyfile:
  ```text
  rag.<your-hostname> {
      encode zstd gzip
      handle /api/* { reverse_proxy api:8000 { flush_interval -1 } }   # flush_interval -1 so SSE streams are not buffered
      handle        { reverse_proxy web:3000 }
  }
  ```
  Caddy gets and renews certificates itself; persist `/data` as a volume or you will hit Let's Encrypt rate limits on rebuilds.
- **Option B, Cloudflare Tunnel (no inbound ports at all; set `open_web_ports = false`).** Two flavours: a quick tunnel (`cloudflared tunnel --url http://localhost:8080`) gives a random `trycloudflare.com` URL, no account or domain needed, fine for a demo but the URL changes and there is no uptime promise; or a named tunnel with your own domain on Cloudflare (free DNS), run as a service with a token. check: Cloudflare Zero Trust free-plan terms and the current `cloudflared` install steps. The tunnel token is a secret (step 9).
- **Decide and write down:** Option A if you want a stable URL with no domain purchase and fewer moving parts; Option B if you want zero open ports (best security posture) and have a domain. Either way, SSE streaming must be tested (see pitfalls).
- **Hints for the tutor:** Explain the ACME HTTP-01 challenge (why port 80 must be open for Caddy), reverse proxying, and why a tunnel works with no inbound port (the VM dials out). Check: "What happens to your certificate if you `docker compose down -v`?"
- **Acceptance check:** `curl -sI https://<host>/` returns 200/30x with a valid certificate (no `-k`); `curl -N https://<host>/api/<your-stream-endpoint>?...` shows tokens arriving incrementally rather than all at once; `nmap -Pn -p 22,80,443,5432,6379,8080 <ip>` from outside shows only the ports you intend (Option B: none except SSH from your IP).
- **Common pitfalls:** SSE buffered by the proxy (tokens appear all at once). Port 80 closed so the certificate never issues. Rate-limited certificate after repeated rebuilds without a persisted `/data`. CORS/`Host` mismatch between the web app's API URL setting and the public hostname. Quick-tunnel URL in a README that dies tomorrow.

---

### Step 9. Secrets handling

- **Goal:** no secret in git, Terraform state, images or cloud-init; the VM has what it needs.
- **Why:** the most common real-world deployment incident. A public repo makes leaks permanent.
- **Mode:** `YOU WRITE` (the inventory and the procedure); AI may write the helper script.
- **Files:** `deploy/env.example`, `deploy/make-env.sh`, `notes/secrets.md`, `.gitignore`.
- **Instructions:**
  1. Inventory every secret: Postgres password, API secret keys/session secret, the Redis password if used, tunnel token (Option B), Hugging Face token (if the model repo is private), GHCR pull token (not needed if the package is public), Kaggle/vLLM API key, Cloudflare token. Write for each: where it's used, where it lives, how to rotate.
  2. `deploy/make-env.sh`: run once on the VM; if `/opt/rag/.env` doesn't exist, generate random values with `openssl rand -hex 24`, write the file with mode 600 owned by `ubuntu`; leave human-supplied secrets (tunnel token, HF token) as `CHANGE_ME` for you to paste over SSH. `deploy/env.example` lists keys only, never values.
  3. Install a pre-commit secret scanner (`gitleaks`, check: current pre-commit hook revision) and run it on the full history: `gitleaks detect`. If anything real appears in history, rotate it first, then clean the history.
  4. Terraform: confirm no secret variables exist. `grep -i -E "password|token|secret|key" infra -r` should show only the public-key variable and comments. `terraform show -json | jq` and look for anything sensitive that landed in state.
  5. GitHub secrets: only what CD needs (with the pull design that's possibly nothing beyond the automatic `GITHUB_TOKEN`).
- **Hints for the tutor:** Explain why `.env` isn't "encrypted by being on a server" and the threat model (a compromised container reading the file; mitigate with least-privilege and not mounting `.env` into containers that don't need it). Check: "Your tfstate leaked. What exactly could an attacker do with it?"
- **Acceptance check:** `gitleaks detect --source . ` exits 0; `ls -l /opt/rag/.env` on the VM shows `-rw-------`; `git log -p -- '*.tfstate' '*.pem' '.env'` is empty; the notes list every secret and its rotation procedure.
- **Common pitfalls:** Putting a password in `terraform.tfvars` "just for now". Passing secrets as `docker build --build-arg` (they persist in image history). Printing secrets in CI logs. A secret in the cloud-init template (readable at `169.254.169.254` from any process on the VM).

---

### Step 10. GitHub Actions CD: multi-arch image, GHCR, pull-based deploy

- **Goal:** merge to `main` -> CI passes -> a multi-arch image is pushed to GHCR -> the VM updates itself within a few minutes -> automatic rollback if the new version isn't healthy.
- **Why:** closes the loop from code to production, and it's the most-asked-about deployment topic in interviews.
- **Mode:** `YOU WRITE` the deploy logic (`pull-deploy.sh` decisions, rollback, gating); `AI MAY WRITE` the workflow YAML boilerplate and the systemd units.
- **Files:** `.github/workflows/deploy.yml`, `deploy/pull-deploy.sh`, `deploy/rag-deploy.service`, `deploy/rag-deploy.timer`.
- **Design (implement this):**
  1. **Workflow `deploy.yml`:** triggers on `push` to `main` (and `workflow_dispatch`). Jobs: `ci-gate` (reuse the existing `ci.yml` via `workflow_call` or require its success: lint, tests, retrieval-metric gate), then `build-push`: log in to `ghcr.io` with `GITHUB_TOKEN` (permissions `packages: write`, `contents: read`), set up QEMU and buildx, build `linux/amd64,linux/arm64` for the API image (and the web image), tag `ghcr.io/<owner>/<repo>-api:sha-<full-sha>`, and use the GitHub Actions cache (`cache-from/to type=gha`). Do not tag `latest`-only: immutability is the point. check: current major versions of the `docker/*` actions and whether free native ARM runners (`ubuntu-24.04-arm`) are available for public repos: native arm64 builds avoid slow QEMU emulation (a multi-arch build under QEMU can take several times longer).
  2. After the push: a smoke-test job pulls the freshly built `amd64` image and runs `docker compose` with the **fake LLM** profile from Phase 9 tests (no model), hitting `/health` and one scripted endpoint. Only on success does the workflow move a moving tag `prod` to this sha (`docker buildx imagetools create -t ...:prod ...:sha-...`).
  3. Make the GHCR package public after the first push (package settings), so the VM pulls without credentials. check: GHCR visibility defaults; linking the package to the repo.
  4. **`pull-deploy.sh` on the VM (YOU WRITE; contract):**
     - Inputs: repo at `/opt/rag/app`, state dir `/opt/rag/state`. Run by a systemd timer every 2 minutes with a lock (`flock`) so runs don't overlap.
     - Steps: `git fetch origin main`; `target=$(git rev-parse origin/main)`; `current=$(cat state/current_sha)`; if equal, exit. Check the image exists: `docker manifest inspect ghcr.io/.../api:sha-$target`; if not (CI still building or failed), exit quietly. Else: save `current` to `state/previous_sha`; `git checkout --detach $target` (compose files and config match the image); `IMAGE_TAG=sha-$target docker compose ... pull && up -d`; wait up to 120 s for `/health` to be 200 **and** one canned `/api` request to return; on success write `state/current_sha`; on failure run the same procedure for `previous_sha` and write a `state/last_failure` file with the log tail.
     - Logging to journald (`journalctl -u rag-deploy`).
  5. Why gate on a git sha, not "latest image": code, compose files and image are always the same commit; rollback is "deploy the previous sha".
  6. **Exercise (optional) SSH push variant:** `appleboy/ssh-action` or plain `ssh` with a restricted key whose `authorized_keys` entry is `command="/opt/rag/app/deploy/pull-deploy.sh",restrict`; trade-off: requires inbound 22 from GitHub's IP ranges (or a tunnel/VPN), which contradicts the `/32` SSH rule. Write two sentences on why you chose pull.
  7. Test the rollback on purpose: push a commit with a deliberately failing `/health` and watch the VM revert; then revert it.
- **Hints for the tutor:** Explain QEMU emulation vs native ARM builds, build cache, image digests vs tags, why `latest` is risky, `flock`. Check: "What stops a PR from a fork from pushing an image?" (the workflow only runs on `push` to `main`; fork PRs don't get write tokens).
- **Acceptance check:** A merge to `main` produces GHCR tags with both architectures (`docker buildx imagetools inspect ghcr.io/<owner>/<repo>-api:sha-<sha>` lists `linux/amd64` and `linux/arm64`); within two timer intervals `cat /opt/rag/state/current_sha` on the VM equals the merged commit; the deliberate-failure test leaves `current_sha` unchanged and `last_failure` populated. Record: CI time, build time, merge-to-live time.
- **Common pitfalls:** Missing `packages: write` permission. A private package the VM can't pull. QEMU builds timing out (use the native ARM runner or split by platform). Deploying a new image against an old compose file (hence checking out the same sha). A health check that only tests the proxy, not the model path. `docker compose pull` pulling `latest` instead of the pinned tag (use `${IMAGE_TAG}` in the compose file). Deploy loop running while a model is mid-download.

---

### Step 11. Fallbacks: Hugging Face Space and a tunnel from the Mac

- **Goal:** two backup ways to keep a public demo URL alive if Oracle capacity, limits or reclamation hit.
- **Why:** the roadmap warns that free tiers change without notice; no free tier should be a single point of failure.
- **Mode:** `AI MAY WRITE` (Dockerfile, README front matter, tunnel command); `YOU WRITE` the decision of what the reduced demo includes.
- **Files:** `deploy/space/Dockerfile`, `deploy/space/README.md` (Space front matter), `docs/fallbacks.md`.
- **Instructions:**
  1. **Cloudflare Tunnel from the Mac (5 minutes):** start the compose stack on the Mac as usual (Ollama native), then `cloudflared tunnel --url http://localhost:3000`. Share the printed URL. Only works while the Mac is on and awake (`caffeinate -i`); the quick-tunnel URL changes each run. Good for a live demo or an interview call.
  2. **Hugging Face Spaces (Docker SDK, free CPU):** a Space is a git repo with a `Dockerfile` and a README whose YAML front matter sets `sdk: docker` and `app_port: 7860`. check: the current free CPU hardware spec (reportedly 2 vCPU, 16 GB RAM), sleep-after-inactivity behaviour, and that free Spaces have no persistent disk. Reduced design: a single container running the API + a read-only prebuilt index baked in (small enough: index files for 150 papers) + llama.cpp server for the 2B GGUF downloaded at startup into `/tmp`, no Postgres/Redis (disable queue, uploads and the semantic cache with config flags), UI served by the same container. Expect slow responses on the free CPU: measure with the benchmark tool (step 12) and put the number in the Space README.
  3. Record a decision table in `docs/fallbacks.md`: URL stability, setup effort, features lost, measured TTFT, when to use.
- **Hints for the tutor:** Explain cold starts (the Space sleeps and the model reloads), why a read-only baked index is a legitimate demo-time simplification, and what that sacrifices (uploads, history).
- **Acceptance check:** the quick tunnel URL loads the UI from your phone on mobile data; the Space builds and answers one cited question (or you've documented the exact failure and a deferral reason).
- **Common pitfalls:** The Space binding to the wrong port. A model download at each cold start timing out. A quick tunnel pointed at the wrong local port. Exposing an unauthenticated admin/Langfuse UI through the tunnel: tunnel only the web/API port.

---

### Step 12. Benchmark harness: `rag bench serve`

- **Goal:** a script that measures TTFT, decode speed, latency percentiles and aggregate throughput for any OpenAI-compatible server at several concurrency levels.
- **Why:** the speed comparison is a headline result of the project; it must be reproducible and honest.
- **Mode:** `YOU WRITE` (workload design, timing logic, metrics, analysis).
- **Files:** `src/rag/bench/workload.py`, `client.py`, `metrics.py`, `report.py`, CLI wiring in `src/rag/cli.py`, `tests/test_bench_metrics.py`, `configs/bench.yaml`.
- **Design (implement this):**
  - **Workload (`workload.py`):** `build_prompts(config, n, seed) -> list[Prompt]`: take `n` questions from `eval/questions.jsonl` (stratified by type, seed 0), run retrieval with the production retrieval config, render the real generator prompt with the top `top_n` chunks. Save to `runs/bench/prompts-<hash>.jsonl` so every backend sees identical prompts. Record prompt token counts (use the server's reported `prompt_tokens`) and report their distribution. Also support a synthetic mode (fixed-length prompts of 500/1000/3000 tokens) to separate prefill cost from decode cost.
  - **Client (`client.py`):** `async stream_one(base_url, key, model, prompt, max_tokens, temperature=0) -> RequestResult` using `httpx` or the `openai` async client with `stream=True` (and `stream_options={"include_usage": true}` if supported; otherwise count tokens from deltas and flag it). Record `t_sent`, `t_first_content` (first non-empty content delta, after thinking-stripping, so reasoning tokens don't fake an early first token), `t_last`, `prompt_tokens`, `completion_tokens`, `error`.
  - **Runner:** for each concurrency `C` in the list (default 1, 2, 4, 8, 16): warm up with 3 discarded requests; then keep exactly `C` requests in flight (an `asyncio.Semaphore`) until `N` requests (default 48) have finished; record wall time. Run each cell `R=3` times, interleaving the order of cells if possible to spread thermal drift.
  - **Metrics (`metrics.py`, pure functions, unit-tested):** `ttft`, `decode_tps = (completion_tokens - 1) / (t_last - t_first)`, `e2e`, `percentile(x, q)` (state your interpolation method), `aggregate_tps = sum(completion_tokens) / wall`, error rate. Report p50 and p95 and a 95% bootstrap CI for p50 and for mean decode speed using the Phase 2 `stats.py` code.
  - **RTT:** `rtt_ms` = median of 20 small `GET /v1/models` (or `/health`) calls. Report it beside every cell; for remote servers also run the benchmark on the server itself when you can (Oracle: via SSH; Kaggle: inside the notebook).
  - **Output:** one JSON per cell under `runs/bench/<backend>-<hardware>-c<C>.json`, an MLflow run named `deploy/<backend>/<hardware>/c<C>` in experiment `rag-deploy` with params (backend, hardware, quant, model alias, `-c`, `-np`, threads, N, max_tokens, git sha) and metrics, and a markdown table via `rag bench report`.
  - **CLI:** `rag bench serve --base-url URL --api-key K --model M --hardware mac-m5|oracle-a1|kaggle-t4 --backend llamacpp|ollama|vllm --concurrency 1,2,4,8 --n 48 --max-tokens 256`.
  - `max_tokens=256` and temperature 0 for every backend; do not use `ignore_eos` to force equal lengths (not portable across servers). Instead report mean completion tokens per cell, and compare decode speed (tokens/s), which doesn't depend on output length.
- **Tests (must pass, no network):** a fake streaming server (or injected async generator) with scripted delays: assert TTFT, decode speed, aggregate throughput and percentile values to the millisecond for a hand-computed scenario (e.g. 3 requests, known timestamps); assert warm-up requests are excluded; assert the in-flight count never exceeds `C`.
- **Hints for the tutor:** Make the learner derive `decode_tps` on paper first. Explain why aggregate throughput can rise while per-request speed falls. Misconceptions: measuring from first byte of the HTTP response rather than first content token; counting thinking tokens; reporting a mean latency (hides tail). Check: "At C=8 per-request speed halves but aggregate throughput doubles; is the server good or bad?" (depends on what users need: that is the point).
- **Acceptance check:** `uv run pytest tests/test_bench_metrics.py -q` passes; `uv run rag bench serve --base-url http://127.0.0.1:8080/v1 --model rag-2b-ft-q4 --backend llamacpp --hardware mac-m5 --concurrency 1,2 --n 12` prints a table and writes MLflow runs; the same prompts file hash appears in two runs.
- **Common pitfalls:** Each backend building different prompts (retrieval nondeterminism): always load the saved prompts file. Counting tokens as words. Timing the first request (cold). Benchmarking the Mac while it is also running something else or on battery. Forgetting that llama.cpp with `-np 1` serializes requests, so C>1 measures queueing, not parallelism; re-run with `-np` equal to C (and a proportionally larger `-c`) and record both.

---

### Step 13. vLLM on a Kaggle GPU

- **Goal:** the fine-tuned HF-format model served by vLLM's OpenAI-compatible server on a free Kaggle GPU, reachable from your Mac.
- **Why:** this is the industry serving path (G4); it demonstrates that nothing in your code is tied to Ollama, and it provides the GPU row of the speed table.
- **Mode:** `AI MAY WRITE` the notebook/script boilerplate; `YOU WRITE` the launch parameters rationale and the verification.
- **Files:** `scripts/kaggle_vllm.py` (or a notebook), `docs/serving.md` (vLLM section).
- **Instructions:**
  1. New Kaggle notebook: Accelerator GPU T4 x2 (a single T4 is enough for a 2B model; the second GPU is idle unless you use tensor parallelism) or P100; **Internet: on**. check: whether the current vLLM release still supports your GPU's compute capability (T4 = 7.5; P100 = 6.0 is likely unsupported by recent vLLM) and supports the Qwen3.5 architecture: read the vLLM docs/release notes and the model card before burning a session. If the stock Kaggle Python env conflicts, install into a clean venv: `pip install uv && uv venv /kaggle/working/v && source ... && uv pip install vllm` (check: the install command in vLLM's docs).
  2. Secrets: add `VLLM_API_KEY` (any long random string) and optionally `HF_TOKEN` in Kaggle Secrets (Add-ons -> Secrets); read them in the notebook, never print them.
  3. Launch (flags to verify with `vllm serve --help`):
     ```bash
     vllm serve <user>/<repo-merged-hf> --served-model-name rag-2b-ft-fp16 \
       --dtype half --max-model-len 8192 --gpu-memory-utilization 0.90 \
       --api-key $VLLM_API_KEY --host 127.0.0.1 --port 8000
     ```
     `--dtype half` because a T4 has no bfloat16 support. Optionally enable prefix caching (check: default in your version) since your system prompt is shared across requests; record whether it was on. Wait for "Application startup complete", then `curl -s localhost:8000/v1/models -H "Authorization: Bearer $VLLM_API_KEY"`.
  4. Expose it: download the `cloudflared` binary in the notebook and run a quick tunnel in the background, parse the `https://<random>.trycloudflare.com` URL from its output, print it. (An alternative is ngrok's free tier; check: terms.) The API key is mandatory; a public unauthenticated GPU endpoint is an abuse magnet.
  5. From the Mac: `export ANSWER_BASE_URL=https://<random>.trycloudflare.com/v1 ANSWER_API_KEY=<key> ANSWER_BACKEND=vllm`; `uv run rag ask --config configs/vllm_ft2b_fp16.yaml "..."`: retrieval and embeddings stay on the Mac (Ollama), only generation goes to Kaggle. Verify thinking is off and citations are produced.
  6. Keep the session alive while you work: sessions are time-limited (check: the current maximum, reportedly around 9-12 hours) and idle sessions are shut down; keep the notebook "Run All" cell blocking (`sleep` loop) with periodic prints. Plan benchmarks and the parity evaluation into a single session; save the vLLM log and version info (`vllm --version`, `nvidia-smi`) in `/kaggle/working` before it ends.
  7. Also run the benchmark **inside** the notebook against `127.0.0.1:8000` (copy `src/rag/bench` as a dataset or `pip install` from your repo) to remove tunnel RTT from the GPU numbers.
- **Hints for the tutor:** Explain PagedAttention and `--gpu-memory-utilization` (how much VRAM vLLM pre-allocates for weights plus KV cache), `--max-model-len` (the KV budget per sequence). Check: "Why does a bigger `max-model-len` reduce the number of concurrent sequences?"
- **Acceptance check:** `curl` against the tunnel URL with the key returns 200 and without the key returns 401; `uv run rag ask` through it returns a cited answer with no `<think>` text; `vllm --version`, GPU name and the exact serve command are saved in `reports/phase10.md`.
- **Common pitfalls:** Internet toggled off (pip and HF downloads fail). A Kaggle session ending mid-benchmark (resumable: the benchmark writes a JSON per cell, rerun only the missing cells). Out-of-memory at start: lower `--max-model-len`/`--gpu-memory-utilization`. Using the GGUF with vLLM (use the HF-format merged model for the vLLM path; GGUF support is experimental, check). Merged-model dtype mismatch (a LoRA adapter not merged: serve base + adapter only if you've verified vLLM LoRA flags).

---

### Step 14. Run the benchmarks and the quality-parity evaluation

- **Goal:** fill the speed table and answer "does serving change quality?" with confidence intervals.
- **Why:** this is the measured result of the phase.
- **Mode:** `YOU WRITE` the analysis; commands are provided.
- **Files:** `reports/phase10.md`, MLflow experiment `rag-deploy`, `runs/bench/*`.
- **Instructions:**
  1. **Prompts:** build once on the Mac: `uv run rag bench prompts --config configs/prod_ft2b_q4.yaml --n 48 --seed 0` (your CLI from step 12) and copy `runs/bench/prompts-<hash>.jsonl` to the VM and into the Kaggle session.
  2. Run the matrix (hardware x backend):

     | Row | Hardware | Server | Weights | Run where |
     |---|---|---|---|---|
     | A | Mac M5 | Ollama | GGUF Q4_K_M | Mac, localhost |
     | B | Mac M5 | llama-server | same GGUF | Mac, localhost |
     | C | Oracle A1 (2 OCPU) | llama-server (`-t 2`) | same GGUF | on the VM, localhost |
     | C' | same | same | same | from the Mac over the internet (user-perceived, includes RTT) |
     | D | Kaggle T4 | vLLM | HF fp16 | inside the notebook, localhost |
     | D' | same | same | same | from the Mac through the tunnel |
     Rows A to C also on a second quant if time allows (Q8_0 vs Q4_K_M on the VM; the quantization trade-off in speed). Concurrency sweep `1,2,4,8` (add 16 on D). For rows B and C start the server with `-np` equal to the highest concurrency and a matching `-c`; record `-np`/`-c`. Always on power for the Mac; repeat the C=1 cell at the end of the Mac runs to measure thermal drift.
  3. **Prefill vs decode (VM only):** run the synthetic prompt lengths 500/1000/3000 at C=1 and fit TTFT as a line in prompt tokens: slope = prefill cost per token. Use it to compute the TTFT you'd save with `top_n` 5 -> 3 and with prefix caching on the system prompt.
  4. **Quality parity (the harness, per G4):**
     ```bash
     # Row B/C weights (GGUF Q4) served by llama.cpp (on the Mac or through the VM)
     ANSWER_BASE_URL=http://127.0.0.1:8080/v1 ANSWER_BACKEND=llamacpp \
       uv run rag eval run configs/prod_ft2b_q4.yaml
     # Same fine-tuned model, fp16 weights, vLLM on Kaggle (judge and embedder stay on the Mac's Ollama)
     ANSWER_BASE_URL=https://<tunnel>/v1 ANSWER_API_KEY=... ANSWER_BACKEND=vllm \
       uv run rag eval run configs/vllm_ft2b_fp16.yaml
     uv run rag eval compare <hash_q4> <hash_fp16>
     ```
     The two configs differ only in `generator.model` (`rag-2b-ft-q4` vs `rag-2b-ft-fp16`) so they get different config hashes: without that, the batch runner's resume keys would treat answers from one backend as already done for the other. The judge runs on the Mac's Ollama as in Phase 2 (one 8-9B model at a time: generate all answers first, judge after, as the harness already does). Optionally, evaluate the Oracle-served model through its public URL too, to prove the deployed system, not only the model, gives the same numbers.
  5. **Interpret:** quantization effect = fp16 vs Q4 on correctness, faithfulness, citation accuracy, refusal accuracy with paired-bootstrap intervals. "No clear difference" is a valid, publishable result. Also compare to the Phase 6 table: the production number must match the Phase 6 fine-tuned row for the same config, within noise.
  6. Fill the speed table in `reports/phase10.md`: for every row and concurrency, TTFT p50/p95, decode tokens/s (p50), e2e p50/p95, aggregate tokens/s, error rate, RTT. Add the cost/availability column (free, availability caveats).
- **Experiments to record:** see the table below.
- **Hints for the tutor:** Push the learner to explain every surprise (for example "Ollama and llama-server differ by 20% on the same Mac: why?" Candidate causes: different default batch sizes, flash attention, context size, KV cache type). Don't let them change two things at once between cells (rule 9).
- **Acceptance check:** MLflow experiment `rag-deploy` has one run per cell with the naming scheme; the speed table has no empty cells (or an explicit "not run: reason"); `rag eval compare` output for Q4 vs fp16 is pasted into the report with its verdict.
- **Common pitfalls:** Comparing runs whose prompt files differ. Benchmarking Oracle only from the Mac (RTT and your home Wi-Fi dominate). Forgetting `-np` and concluding "concurrency doesn't scale". Treating the first Kaggle cell as typical (GPU clocks and caches). Letting the Mac sleep mid-sweep.

---

### Step 15. Final technical report and GitHub Pages

- **Goal:** a public write-up that reads like a short paper and is reproducible from the repo.
- **Why:** this is what a recruiter or hiring manager actually reads. It is also the project's rule 3 at full scale.
- **Mode:** `YOU WRITE` (all prose, analysis and figure selection); `AI MAY WRITE` figure-generation boilerplate and the Pages workflow.
- **Files:** `site/index.md` (the report), `site/_config.yml`, `site/assets/*.svg|png`, `scripts/make_report_figures.py`, `.github/workflows/pages.yml`, `reports/phase10.md`.
- **Structure of the report (the headings to use):**
  1. **Abstract** (5 sentences: the task, the system, three headline numbers, the deployment, the main lesson).
  2. **Task and corpus:** 150 recent arXiv papers, why recent, the closed-book filter, test set composition (counts per type).
  3. **System architecture:** one diagram (data flow from ingest to answer, plus the deployment topology: Mac dev, GitHub Actions, GHCR, Oracle VM, Kaggle vLLM). Draw it as a Mermaid or Excalidraw diagram and **export to SVG committed in `site/assets/`** (GitHub-flavoured Mermaid isn't rendered by the default Jekyll build).
  4. **Evaluation methodology:** test set, retrieval and answer metrics, judge validation (kappa per criterion), bootstrap intervals. Be explicit about what the judge is and isn't trusted for.
  5. **Results across phases: the score card.** One table, one row per milestone, columns = overall recall@5 / MRR / nDCG@10 and correctness, faithfulness, citation accuracy, refusal accuracy, each with its 95% interval and the run hash:
     Phase 1 baseline dense, BM25; Phase 2 baselines; best Phase 3 retriever (hybrid / rerank / contextual / ColBERT: each ablation as its own row, including negative results); Phase 5 trained embedder and reranker; Phase 6 base 4B, prompted 4B, fine-tuned 2B (SFT), fine-tuned 2B (SFT+DPO), 8B teacher; Phase 7 agent; Phase 8 multi-agent report metrics; Phase 9 production config. Pull numbers from MLflow with a script (`make_report_figures.py` reads `mlflow.db` and writes the markdown table and PNG/SVG plots), so the report regenerates rather than being hand-copied.
  6. **Training results:** the Phase 5 and 6 curves and tables (loss curves, data sizes, training time and hardware for Kaggle vs Mac MLX), what DPO changed in faithfulness and refusals, with intervals.
  7. **Serving and speed comparison:** the table from step 14 plus two charts: decode tokens/s by hardware at C=1, and aggregate tokens/s vs concurrency per backend; the quantization quality-parity result; the prefill/decode finding; cost per row.
  8. **Deployment:** Terraform design, cloud-init, pull-based CD, HTTPS, secrets, resource budget; one paragraph on the capacity/limits experience and what you'd do differently.
  9. **Failures and negative results:** at least five, each with the evidence (e.g. a technique that didn't help, a judge criterion below kappa 0.6, a bug found by a measurement).
  10. **Lessons learned** (6-10 sentences each backed by a number from this project) and **limitations** (small judge, 150 papers, one test set, single-run hardware numbers, free-tier volatility).
  11. **Reproduce it:** exact commands to clone, set up, run the eval and deploy; link the repo, the live demo, the model on the Hub, the MLflow export.
  12. **Appendix:** config hashes for every table row, library versions (`uv.lock` commit), hardware, dates.
- **Publishing on GitHub Pages (free):** put the site in `site/` (not `docs/`, which already holds your design documents). Use a GitHub Actions Pages workflow: build with Jekyll (`actions/jekyll-build-pages` with `source: ./site`), then `actions/upload-pages-artifact` and `actions/deploy-pages`; repo Settings -> Pages -> Source: GitHub Actions. check: the current versions of these actions and the permissions block (`pages: write`, `id-token: write`). Alternatively commit hand-written HTML. The URL is `https://<user>.github.io/<repo>/`.
- **Figures rules:** every chart shows intervals; label units; same colours for the same system across charts; no chart without a one-sentence "what to notice" caption. Charts regenerate from `make_report_figures.py` (a Makefile target `make report`).
- **Hints for the tutor:** Act as an editor: ask "what is the claim of this paragraph, and which number supports it?" Strike any adjective not backed by a number. Force the learner to put negative results in. Check: "If a reader only reads the abstract and the score card, what do they take away?"
- **Acceptance check:** `make report` regenerates tables and figures from MLflow without manual edits; the Pages workflow succeeds and the public URL renders the architecture SVG and every table; a colleague (or the AI acting as a cold reader) can reproduce one number from the "Reproduce it" section; every number in the abstract appears in the results tables with the same value.
- **Common pitfalls:** Copying numbers by hand and drifting from MLflow. Reporting point estimates without intervals. Mixing runs from different test-set versions in one table (check the test-set hash column). Mermaid not rendering on Pages. Publishing the OCI public IP and tunnel tokens in logs or screenshots. Using the live-demo URL in the report when the VM may be destroyed later (see step 18: link a recorded demo too).

---

### Step 16. Demo video (3 minutes)

- **Goal:** a 3-minute screen recording that shows the system working and tells the story.
- **Why:** most people won't read a 3,000-word report first.
- **Mode:** `YOU WRITE` (script and recording); AI may help trim wording.
- **Files:** `site/assets/demo.mp4` (or an unlisted YouTube link), `notes/demo-script.md`.
- **Script (adapt; time-boxed):**

  | Time | Screen | Narration (about 140 words per minute, so 20-25 words per line) |
  |---|---|---|
  | 0:00-0:15 | Title + the live UI | "This answers questions about 150 recent AI papers with page-level citations, runs on free infrastructure, and says so when it doesn't know." |
  | 0:15-0:50 | Ask a single-fact question, streaming answer, click a citation to open the PDF page | Show tokens streaming, the citation link, the PDF page highlighted. |
  | 0:50-1:15 | Ask an unanswerable question | Show the refusal. "Correct refusal rate went from X to Y after fine-tuning." |
  | 1:15-1:50 | Ask a multi-hop question with the agent mode, show the trace in Langfuse (recorded locally) | "The agent decomposes, retrieves twice, checks grounding." Give the extra latency measured in Phase 7. |
  | 1:50-2:20 | Architecture diagram | One pass through ingest, retrieval, generation, evaluation, deploy. |
  | 2:20-2:50 | The score card and the speed table | "Every change was measured with confidence intervals. The 2B model I trained serves on a free ARM CPU at N tokens per second, and on a free GPU at M." |
  | 2:50-3:00 | Repo + report URL | Call to action: where the code and write-up are. |
- **Instructions:** record at 1080p with macOS's built-in screen recorder (`Cmd+Shift+5`), clean browser profile, notifications off, rehearse once, record the Oracle-served URL (not localhost) so the video proves the deployment. Keep one backup recording from the Mac-tunnel fallback.
- **Hints for the tutor:** Have the learner write the numbers into the script from `reports/phase10.md`, not from memory. Check: "What's the one sentence a viewer should repeat to a friend?"
- **Acceptance check:** the video is at most 3:00, shows a public HTTPS URL in the address bar, shows a cited answer and a refusal, and the numbers spoken match the report.
- **Common pitfalls:** A cold start making the first answer take a minute on camera (warm the model before recording, and say honestly it's a CPU: cut or speed up the wait, and say so in the caption). Leaking tokens or your IP in the terminal. Exceeding 3 minutes.

---

### Step 17. Portfolio and resume bullets

- **Goal:** 4-6 resume bullets and a README header derived from your own measured numbers.
- **Why:** the project's value shows up only if you can state it in one line with evidence.
- **Mode:** `YOU WRITE`.
- **Files:** `notes/resume-bullets.md`, `README.md` (top section: one-sentence pitch, live demo link, report link, a small results table).
- **Bullet formula:** *verb + what + how + measured result (+ constraint)*. Every number must exist in `reports/` with a run hash; no number you can't defend in an interview. Template (replace placeholders with YOUR numbers, delete any you can't back):
  - "Built a RAG assistant over 150 recent arXiv papers from scratch (own BM25 and vector search), then raised recall@5 from `X` to `Y` (95% CI `[a, b]`) with hybrid search, reranking and contextual retrieval, all evaluated on a 200+ question set with a judge validated at Cohen's kappa `K`."
  - "Fine-tuned a Qwen 2B model with LoRA + DPO on `N` distilled examples (Kaggle T4, `H` GPU-hours), improving faithfulness by `P` points and correct refusals from `X%` to `Y%`, within `Z` points of the 8B teacher."
  - "Deployed on Oracle Cloud's free tier using Terraform and cloud-init; GitHub Actions builds multi-arch images and a pull-based deployer rolls out and rolls back automatically; merge-to-live in `T` minutes at $0/month."
  - "Benchmarked serving stacks (llama.cpp on Apple Silicon and on a 2-core ARM VM, vLLM on a T4): `A` tokens/s decode on CPU vs `B` on GPU, `C`x aggregate throughput at concurrency `N`; quantization to Q4 changed answer quality by `D` points (no clear difference at 95%)."
  - "Built an agentic multi-hop RAG pipeline (LangGraph) and MCP server, improving multi-hop correctness by `E` points at `F` s extra latency."
  - "Wrote a technical report with reproducible tables and figures generated from MLflow; link."
- **Hints for the tutor:** Challenge each number: "Which run? Which test set version? What's the interval?" Delete adjectives. Prepare the one-minute spoken version of each bullet.
- **Acceptance check:** every number in the bullets appears in the report with the same value, and the learner can state the source run for each without notes.
- **Common pitfalls:** Rounding up. Quoting a point estimate when the interval includes zero as an "improvement". Claiming scale the project didn't have (it's a demo-scale system).

---

### Step 18. Teardown decision and cost check

- **Goal:** know exactly what is running, what it costs (should be $0), and decide what stays up.
- **Why:** free tiers punish forgotten resources only if you let them; also a deployed demo link has a shelf life.
- **Mode:** `YOU WRITE`.
- **Files:** `reports/phase10.md` (cost section), `docs/teardown.md`.
- **Instructions:**
  1. Oracle: Billing -> Cost Analysis (should read $0); Limits page shows usage within Always Free limits; budget alert still configured. List resources: `terraform state list`.
  2. Decide: keep the VM running for the portfolio (set a reminder every month to check the console and the rule about idle reclamation) or `terraform destroy` (recreate in minutes from the code, which is itself the point of Terraform). If you destroy, point the report and README to the recorded demo and the Hugging Face Space or the instructions to reproduce.
  3. Back up before destroying: the Postgres dump, the Terraform state file and tfvars (to a private place), the index files, the benchmark JSONs and MLflow database export.
  4. Kaggle: stop the notebook session; delete tunnel URLs from notes. Cloudflare: delete unused tunnels and DNS records. GitHub: remove unused secrets; rotate any token that was ever pasted into a chat.
  5. `terraform destroy` rehearsal: run `terraform plan -destroy` and read the list even if you keep the VM.
  6. In the report, put a cost table: every service used and its monthly cost ($0), plus the free-tier limits you depended on and their date of verification.
- **Hints for the tutor:** Make the learner state the blast radius of `destroy` (boot volume data, public IP). Check: "What would you need to restore the service from scratch, and where is each piece stored?"
- **Acceptance check:** cost analysis screenshot or text showing $0; `docs/teardown.md` lists the exact commands to destroy and to recreate; backups exist and a restore of the DB dump was tested locally.
- **Common pitfalls:** Destroying before backing up the DB and index. Assuming the recreated VM gets the same public IP (it doesn't, so DNS/`sslip.io` names change; use a reserved public IP if you need stability, check whether it is free within Always Free). Leaving a tunnel token valid after deleting the VM.

---

## Experiments to run and record

All logged to MLflow experiment `rag-deploy`; naming `deploy/<backend>/<hardware>/c<C>` for benchmarks and `deploy-eval/<config-hash>` for harness runs. Fixed across all rows unless the "What changes" column says otherwise: the prompt file, `max_tokens=256`, temperature 0, the model's fine-tuned weights (quant is the variable only in E4/E5).

| ID | What changes | What stays fixed | Metric | Decision rule |
|---|---|---|---|---|
| E1 | Ollama vs llama-server on the Mac | model file, prompts, C=1 | TTFT p50, decode tok/s p50 (bootstrap CI) | Report both; the faster one at C=1 is not automatically the production choice: production is llama-server on the VM, so this explains differences, not a pick. |
| E2 | Hardware: Mac vs Oracle A1 vs Kaggle T4 | prompts, `max_tokens` | TTFT, decode tok/s, e2e p50/p95 at C=1 | Fill the speed table; flag any row with p95 > 2x p50 as unstable and rerun once. |
| E3 | Concurrency 1, 2, 4, 8 (16 on GPU); `-np` = C for llama.cpp | hardware, model | aggregate tok/s, per-request decode tok/s, p95 e2e | The "knee": the C where aggregate throughput gain falls below 10% per doubling. Report it per backend. |
| E4 | Quantization on Oracle: Q4_K_M vs Q8_0 (and the GPU fp16 as reference for speed) | hardware, prompts, C=1 and C=2 | decode tok/s, TTFT, RAM used | Pick the highest quantization whose p50 e2e stays under 90 s at C=1 on the VM (your own usability limit; state it). |
| E5 | Quality parity: GGUF Q4 (llama.cpp) vs fp16 (vLLM) | test set, retrieval, prompts, judge | correctness, faithfulness, citation accuracy, refusal accuracy via `rag eval compare` (paired bootstrap) | If every difference's 95% interval includes 0: "no clear difference", ship Q4. If any metric drops significantly: report the drop and decide whether Q8_0 is worth the speed cost (E4). |
| E6 | `top_n` 5 vs 3 on the VM (also needs `rag eval run`) | model, retrieval | TTFT p50, and answer scores | Adopt 3 only if answer scores show no clear regression and TTFT drops by more than 30%; otherwise keep 5. |
| E7 | Embedding server: Ollama vs llama.cpp | index, queries | mean/min cosine, recall@5 via `rag eval retrieval` + `compare` | Switch only if recall@5 shows no clear difference. |
| E8 | Prefill vs decode decomposition: synthetic prompt lengths 500/1000/3000 on the VM | model, `max_tokens` | TTFT vs prompt tokens (slope = prefill s/token) | Use the slope to project TTFT for any `top_n`; report it in the lessons. |
| E9 | Thermal drift on the Mac: repeat first cell at the end | everything | change in decode tok/s | If the drift exceeds 10%, mark Mac rows "thermally limited" and rerun after cooling. |

---

## Checkpoint quiz

Ask one at a time; answers are in "Answers (tutor only)" below.

1. In Terraform, what is the difference between `plan` and `apply`, and why should you save a plan with `-out`?
2. Why must `terraform.tfstate` never be committed, even if the config has no passwords?
3. A teammate changes `memory_in_gbs` on an `oci_core_instance` and `plan` says "must be replaced". What does that mean for the data on the VM, and what would you check first?
4. Your security list allows 443 but a browser times out. Name three other places the failure could be.
5. Why are SSH and the database ports not open to `0.0.0.0/0`, and what would you change if your home IP changes?
6. Explain prefill vs decode. Which one makes the first token slow, and which one limits tokens/s after that? What do you shorten to speed up the first token?
7. A 2B model at Q4_K_M weighs about 1.3 GB. If your VM's usable memory bandwidth is 12 GB/s, what's the rough upper bound on decode speed, and why is the real number lower?
8. You start `llama-server -c 8192 -np 4`. How many tokens of context does each concurrent request get, and what happens to a 5,000-token RAG prompt?
9. What do PagedAttention and continuous batching each fix? Which workload (1 user or 16 users) shows vLLM's advantage, and why?
10. In the deploy script, why does the VM deploy by git sha rather than `docker compose pull` of `latest`? What does rollback mean in that design?
11. Your CD builds `linux/arm64` under QEMU and takes 40 minutes. Name two fixes.
12. Where do you put the Postgres password, and where must it never appear (name three places)?
13. Your benchmark shows p50 TTFT of 8 s from the Mac to the Oracle VM but 6 s when run on the VM. What explains the 2 s, and what would you report?
14. You evaluate the fp16 vLLM model and the Q4 GGUF with the same config name and the batch runner "finishes instantly" the second time. What happened, and how does the design avoid it?
15. Quantization changed correctness from 0.62 to 0.60 with a paired-bootstrap interval of [-0.06, +0.02]. What do you conclude?

### Answers (tutor only)

1. `plan` computes the diff between config, state and reality without changing anything; `apply` executes changes. `-out` saves exactly what was reviewed so apply doesn't re-plan with changed inputs (what you reviewed is what runs).
2. State is plain JSON and includes resource attributes, often including generated passwords, keys and IPs. Also it's the source of truth: committing it invites merge conflicts and leaks. Use git-ignore and back it up privately (or remote state with locking).
3. The VM will be destroyed and recreated, so everything on its boot disk is lost (DB volumes, `.env`, model files unless on separate persisted storage). Check which attribute forces replacement in the plan; consider resizing in place if the provider supports it, back up first.
4. The VM's local iptables (Oracle Ubuntu images block by default), nothing listening/wrong bind address (process on 127.0.0.1 only), the proxy or container not running, no route/IGW, DNS pointing elsewhere, certificate issuance failing because port 80 is closed.
5. Exposed services get scanned and attacked within minutes; databases have no business being public. If your IP changes, update `ssh_allowed_cidr` and re-apply (or use the cloud console's Cloud Shell, or use a tunnel/Tailscale for SSH).
6. Prefill processes the whole prompt in parallel, is compute-bound, and sets time-to-first-token. Decode generates one token at a time, is memory-bandwidth-bound, and sets tokens/s. Shorten the prompt (`top_n`, chunk size), use prefix caching, quantize, or use a faster CPU.
7. About 12 / 1.3 = 9 tokens/s at best. Real is lower: not all bandwidth is usable by 2 cores, the KV cache and activations also read memory, compute and overhead add up, and bandwidth isn't perfectly utilised. You measure it.
8. 8192 / 4 = 2048 tokens each. A 5,000-token prompt doesn't fit; the server errors or truncates silently depending on the version, giving wrong or failed answers. Raise `-c` to `-np x needed length` or lower `-np`.
9. PagedAttention removes KV-cache memory fragmentation/waste, so more sequences fit. Continuous batching schedules requests into the running batch at each step so the GPU stays busy. The advantage shows with 16 users: aggregate throughput scales with batch size; with one user the GPU is underused and the gap is small.
10. A sha ties code, compose files and image together (no mismatch), makes deploys reproducible and auditable, and `latest` can change under you. Rollback = deploy the previous known-good sha (stored in state) and verify health.
11. Use native ARM runners (`ubuntu-24.04-arm` if available, check) and build each platform natively then merge manifests; use build cache (`type=gha`); reduce image size / improve layer caching (dependencies before source); build arm64 only for the deploy path.
12. In a root-only (600) `.env` on the VM, generated there or copied via SSH (and CI secrets for GitHub if needed). Never in git, Terraform variables/state, Docker image layers or build args, cloud-init user data, or CI logs.
13. Network round-trip time plus TLS, the tunnel/proxy and your home connection. Report both: server-side numbers for hardware comparison, from-Mac numbers for user-perceived latency; report measured RTT.
14. The resume key (qid + question + config hash) matched, so cached answers from the first run were reused. The design avoids it by giving each serving variant a different model alias in the config (different config hash), and by never reusing a run folder across backends.
15. The interval includes zero, so the difference is "no clear difference" at this test-set size. You can't claim quantization hurt or didn't; you can say any loss is likely under about 6 points. Decide using speed; consider more questions if a precise bound matters.

---

## Reading list

| Item | What to look for | Step |
|---|---|---|
| Terraform documentation: "Get Started" and "State" pages (developer.hashicorp.com/terraform) | How state, plan and providers interact; the "sensitive values in state" warning | 2, 3 |
| Terraform Registry: `oracle/oci` provider docs (`oci_core_instance`, `oci_core_security_list`, `oci_core_images`) | Required arguments and the shape_config block | 3, 4 |
| Oracle docs: "Always Free Resources" and the compute shapes page | Current A1 OCPU/memory limits and idle-reclamation wording | 1, 4 |
| cloud-init documentation (cloudinit.readthedocs.io): "Cloud config examples" | `packages`, `write_files`, `runcmd` semantics and ordering | 4 |
| Caddy docs: "Automatic HTTPS" and `reverse_proxy` | Which ports ACME needs and the `flush_interval` option for streaming | 8 |
| Cloudflare docs: "Cloudflare Tunnel" (quick tunnels and named tunnels) | The outbound-only model and what quick tunnels don't promise | 8, 11, 13 |
| Docker docs: "Multi-platform builds" and GitHub Actions "Build and push" | QEMU vs native builders; cache backends | 10 |
| GitHub docs: "Working with the Container registry" | Package visibility and the `GITHUB_TOKEN` permissions | 10 |
| Kwon et al., "Efficient Memory Management for Large Language Model Serving with PagedAttention" (SOSP 2023, arXiv 2309.06180) | Fragmentation numbers and the block table figure | 13, 14 |
| Yu et al., "Orca: A Distributed Serving System for Transformer-Based Generative Models" (OSDI 2022) | The idea of iteration-level scheduling (continuous batching) | 12, 14 |
| vLLM documentation: "OpenAI-Compatible Server" and "Performance and Tuning" | The flags you set and what each does | 13 |
| llama.cpp repository: `tools/server` README | `-np`, `-c`, `--embeddings` and slot behaviour | 6, 12 |
| Pope et al., "Efficiently Scaling Transformer Inference" (MLSys 2023) | Why decode is memory-bound; prefill vs decode economics | 12, 14 |
| Google SRE Book, ch. "Monitoring Distributed Systems" (four golden signals), and Dean and Barroso, "The Tail at Scale" | Why p95/p99, not mean | 12 |
| Gregg, "USE method" (brendangregg.com) | A checklist for explaining a slow VM | 7, 14 |

---

## Interview prep

1. **Walk me through how you deployed this system.** Terraform creates VCN, subnet, security list, VM; cloud-init installs Docker; compose stack runs behind Caddy/Tunnel; GitHub Actions builds multi-arch images; the VM pulls and deploys by sha and rolls back on failed health checks. Give your merge-to-live time `T` and cost $0.
2. **What's in Terraform state and why is it sensitive?** Resource ids and attributes in plain text, sometimes secrets; local state in a git-ignored folder, backed up privately; remote state with locking for teams. Mention a time `plan` showed a forced replacement and what you did.
3. **Why did you choose pull-based deploys?** No inbound SSH from changing GitHub ranges, no deploy key in CI, deploy by sha for consistency, rollback is previous sha. Cost: up to one polling interval of delay (`2 min` in my setup). Quote the measured merge-to-live time.
4. **How fast is your model on the free VM, and why?** Quote measured decode tokens/s `A` and TTFT `B` s for a `P`-token prompt; explain prefill (compute) vs decode (bandwidth); the levers (`top_n`, quantization, streaming); the E8 slope.
5. **llama.cpp vs vLLM: when do you use each?** Single-user/CPU/edge vs multi-user GPU; show your concurrency curve: aggregate tokens/s `X` at C=1 vs `Y` at C=8 for each; per-request speed trade-off; vLLM needs HF weights and a CUDA GPU.
6. **Did quantization hurt quality?** Paired bootstrap on the same questions: Q4 GGUF vs fp16 vLLM, differences with 95% intervals (cite them). "No clear difference" means you can't distinguish at this test size; speed gain `S`x justifies Q4.
7. **How did you keep the code portable across Ollama, llama.cpp and vLLM?** OpenAI-compatible API, per-role base URLs and backend adapter for the thinking-off switch, model aliases in YAML so config hashes differ; tests with a fake client; the harness ran unchanged against all three.
8. **How do you manage secrets?** Inventory, root-only env file generated on the VM, no secrets in git/state/user-data/images, gitleaks in pre-commit and CI, rotation procedure. Offer a leak you prevented or found.
9. **How do you benchmark an LLM server correctly?** Real prompts, warm-up, streaming TTFT, decode speed, p50/p95, concurrency sweep, repeated runs with intervals, network RTT separated, thermal drift check. Mention the mistake you caught (e.g. `-np` too low so concurrency just queued).
10. **What went wrong or surprised you in this phase?** Concrete: capacity attempts count `N`, iptables blocking 443, SSE buffering, tokens/s lower than predicted by bandwidth math. Say what you changed.
11. **How would this scale to 100 users?** One free VM can't; discuss GPU server with vLLM, autoscaling, queueing, caching, a managed DB, observability; give the throughput numbers that show where the single VM saturates (the E3 knee).
12. **What did you learn about free tiers?** Oracle cut A1 from 4 OCPU/24 GB to 2/12 mid-2026 (verify); the design had fallbacks (Space, tunnel) and ran locally, so no free tier was a single point of failure.

---

## Phase report template (`reports/phase10.md`)

```markdown
# Phase 10 report: Deploy and serve

Date range: ... Total hours: ...

## 1. What I built
- Infra: Terraform modules (network, compute), cloud-init, region ..., shape ..., OCPU/GB ... (verified limit: ...)
- Capacity attempts: N tries over T hours; workaround used: ...
- Stack on VM: services and memory table (predicted vs measured)
- HTTPS: Caddy / Tunnel, hostname ..., why
- CD: workflow run times (CI ..., build ..., merge-to-live ...), rollback test result
- Secrets: inventory summary and scanner result
- Fallbacks: HF Space (works / not), Mac tunnel

## 2. Serving setup
| Server | Version | Weights | Flags (full command) |
|---|---|---|---|
(llama-server Mac, llama-server Oracle, Ollama Mac, vLLM Kaggle: include GPU name, vllm version)

## 3. Speed results (C=1, then sweep)
| Row | Hardware | Backend | RTT ms | TTFT p50/p95 s | Decode tok/s p50 [CI] | e2e p50/p95 s | Agg tok/s at C=1/2/4/8 |
|---|---|---|---|---|---|---|---|
Notes: thermal drift ...; prompts file hash ...; prompt token distribution ...

## 4. Prefill vs decode (VM)
Slope s/token = ...; projected TTFT for top_n 5/3 = ...

## 5. Quality parity
| Metric | Q4 GGUF (hash) | fp16 vLLM (hash) | Diff [95% CI] | Verdict |
|---|---|---|---|---|
Embedding parity: mean cos ..., min cos ..., recall@5 diff ...

## 6. Experiments table (E1-E9): result and decision for each

## 7. Cost check
| Service | Monthly cost | Free-tier limit relied on | Verified on |
|---|---|---|---|

## 8. What surprised me / what I'd change
## 9. Open issues / limitations
## 10. Links: live demo, report, repo, model repo, video
```

---

## Definition of done

- [ ] `terraform apply` from a clean checkout creates the network and VM; `terraform destroy` removes them; no state, key or tfvars in git.
- [ ] A public HTTPS URL answers a cited question and refuses an unanswerable one, with streaming working.
- [ ] A merge to `main` deploys automatically (pull-based), a multi-arch image exists in GHCR, and a deliberate bad deploy rolled back.
- [ ] No secrets in git history (`gitleaks` clean), Terraform state, images or cloud-init; `/opt/rag/.env` is mode 600.
- [ ] `ANSWER_BASE_URL` / `EMBED_BASE_URL` / `JUDGE_BASE_URL` per-role settings implemented with tests; the harness ran against llama.cpp and vLLM without code changes.
- [ ] Embedding parity check done and recorded.
- [ ] vLLM served the fine-tuned HF model on a Kaggle GPU with an API key, reachable from the Mac.
- [ ] `rag bench serve` tested and run: speed table complete (Mac, Oracle CPU, Kaggle GPU) with p50/p95, concurrency sweep and RTT.
- [ ] Quality parity (Q4 GGUF vs fp16) evaluated with `rag eval compare`.
- [ ] Fallbacks documented (Space and Mac tunnel), at least the tunnel verified.
- [ ] Final report published on GitHub Pages with architecture diagram, cross-phase score card with intervals, training results, speed comparison, negative results, lessons.
- [ ] 3-minute demo video recorded and linked.
- [ ] Resume bullets written with every number traceable to a run.
- [ ] Cost check shows $0; budget alert exists; teardown decision made and documented.
- [ ] `reports/phase10.md` written; checkpoint quiz done.

---

## Handoff

The roadmap ends here. What the "After the roadmap" items (below) need from this phase:
- The live (or reproducible) deployment and the `deploy/` + `infra/` code, so new experiments can be served the same way.
- `rag-deploy` MLflow experiment and `runs/bench/` data: baseline serving numbers to compare any new model against.
- `src/rag/bench/` and the per-role endpoint settings: any new model or server (a GraphRAG LLM, a multimodal model) reuses them.
- The final score card with run hashes: the baseline every extension must beat with a confidence interval.
- `docs/teardown.md` and the cost table: how to bring the stack up and down in minutes.
- The list of free-tier limits you depended on and the date you verified them.

---

## After the roadmap (stretch projects)

Pick one at a time. Each follows the same three rules: write a one-page plan with a metric before any code, measure on the Phase 2 harness (or a clearly separate test set when the task differs), and write a short report.

**1. GraphRAG with Neo4j Community.** Question it answers: do explicit relations between papers (cites, extends, compares-against, uses-dataset) help the multi-hop and cross-paper-comparison question types? Plan: run Neo4j Community Edition (free, check: current licence and Docker image) in a container; extract entities and relations per paper with the local 8-9B model as an overnight resumable batch job (`src/rag/graph/extract.py`, JSONL output, validated against a small hand-labelled sample of 20 papers for precision); load nodes (Paper, Method, Dataset, Metric) and edges into Neo4j; implement a `GraphRetriever` behind the existing `Retriever` interface that finds seed entities in the question, expands 1-2 hops with Cypher, and returns the chunks of the connected papers, fused with the dense/hybrid retriever by RRF. Evaluate with `rag eval retrieval` on the multi-hop and comparison subsets first (the only types where it should help), then `rag eval run` for the finalist, paired bootstrap against the best Phase 3 config. Expect a mixed result; report extraction cost and errors honestly (graphs built by small models are noisy), and cost per query. Decision rule: adopt only if multi-hop recall or correctness improves with an interval excluding zero, without a regression elsewhere.

**2. Multimodal retrieval with ColPali on Kaggle.** Question: do figures and tables, which text extraction mangles, become retrievable if you embed page images? Plan: render each PDF page to an image (PyMuPDF), embed pages with a ColPali-family late-interaction model on a Kaggle GPU (check: the current model names on the Hugging Face Hub and the `colpali-engine` library API; confirm it fits a T4 in fp16 or with quantization and the Kaggle session's time limit; checkpoint after every N pages so the job resumes), store multi-vector page embeddings (check: Qdrant's multivector support) and implement a `PageImageRetriever` mapping the page hit back to `(paper_id, page)`, which matches the existing evidence format (quote-based evidence needs a page-level approximation: count a hit when the page contains the evidence quote). Write 30 new questions that need a figure or table value (hand-written, reviewed, closed-book filtered) as a separate test set, since your current set was generated from text. Compare text-only, ColPali-only and fused retrieval; report storage size and indexing hours (late-interaction indexes are large). The generator also needs to read an image or the retrieved page text; start with passing OCR'd or text-extracted page content to avoid needing a vision-language answer model on the Mac.

**3. DSPy prompt optimisation against the eval set.** Question: can an automatic optimiser find a better prompt for the answer or query-rewrite step than your hand-written one, without overfitting? Plan: install DSPy (check: current API; its signatures, modules and optimisers such as MIPROv2 or BootstrapFewShot change between versions), wrap your generator as a DSPy module using your OpenAI-compatible client pointed at local Ollama, and define the metric as a function of your validated graders (only criteria with kappa >= 0.6) plus the code-checked citation and refusal metrics. Split the test set into a tuning set and a held-out set **before** optimising (for example 60/40, stratified by type; the held-out set is touched once); run the optimiser overnight under the batch-runner discipline (each trial is many judge calls: budget the judge hours first). Compare hand prompt vs optimised prompt on the held-out set with the paired bootstrap, and read the winning prompt: if the gain is 3 points with an interval spanning zero, report no clear difference. Watch for judge exploitation (the optimiser learns what the 8B judge likes); spot-check 20 answers by hand.

**4. Reproduce a recent paper's result.** Question: can you get within error of a published number on your own setup, and what had to be true for it to match? Plan: choose a paper from your corpus (so it's also your domain) whose headline result is runnable on free hardware: a retrieval or reranking method on a public benchmark with released code or a precise recipe. Before coding, write down the claim (metric, dataset, number, the baseline) and a tolerance (for example within 2 points or the paper's own interval). Reproduce the baseline first, then the method, logging configs and seeds in MLflow; run on Kaggle if needed. Keep a deviations log: every difference from the paper (data version, hyperparameters, library versions) and what you couldn't determine. Report one of three outcomes: reproduced, partially reproduced with a diagnosis, or not reproduced with the evidence you gathered; all three are good write-ups. If time permits, run the method on your own test set via the Phase 2 harness to see whether the published gain transfers.
