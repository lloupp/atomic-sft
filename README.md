# atomic-sft

Fine-tune (LoRA SFT) para ensinar o modelo local do Atomic Chat (llama.cpp, `192.168.0.108:1337`) a
trabalhar **como o DeepSeek nas sessões do Hermes**: planejar em 1–3 frases e emitir **várias
`tool_calls` independentes na mesma mensagem** (lote), usar todos os resultados juntos e só então
decidir o próximo passo ou responder.

## Conteúdo

| caminho | o que é |
|---|---|
| `data/train.jsonl`, `data/val.jsonl` | dataset: linhas `{"messages": [...], "tools": [...]}` (formato chat + `tool_calls` OpenAI) |
| `data/tools.json` | schemas das ferramentas do profile Hermes `atomic` (execute_code, patch, read_file, search_files, terminal, write_file + bridges) |
| `data/system_prompt.txt` | system prompt usado em cada exemplo (o do profile `atomic` + bloco "Tool-calling discipline" do `SOUL.md`) |
| `data/meta.json` | contagens e origem da geração |
| `scripts/build_atomic_sft_dataset.py` | gera o dataset a partir dos `state.db` do Hermes (sessões de modelos fortes: deepseek, gpt-6, muse-ember, claude) |
| `train_lora.py` | treino LoRA/QLoRA com TRL `SFTTrainer` + PEFT |

### Dataset atual

- **75 exemplos de treino** / 1 de validação: **51 turnos reais** de 13 sessões (10 turnos com
  `tool_calls` paralelas reais) + **24 sintéticos** de leitura independente em lote.
- Só com ferramentas do profile `atomic`, sem turnos interrompidos, sem resultados de
  loop/`[anti-loop]`, resultados de ferramenta truncados em 4000 chars.

Regenerar (a partir do Hermes local):

```bash
python3 scripts/build_atomic_sft_dataset.py --out data --repeat-multi 2 --synthetic 48
```

## RTX 3060 — o que dá e o que não dá

A **3060 (12 GB; 8 GB em notebook) não treina o Qwen4-35B-A3B**: mesmo em QLoRA 4-bit os pesos
congelados ocupam ~18–20 GB antes de ativações/otimizador (é o mesmo motivo pelo qual ele só roda
em IQ1_S aí). Caminhos realistas:

1. **Treinar um Qwen menor na própria 3060 (mesmo dataset, mesmo formato)** — QLoRA 4-bit cabe
   até ~8–9B (ex.: `Qwen/Qwen3-8B`), seq 4096–8192, batch 1 + grad accum 8–16, ~1–3 h. Depois
   rode *esse* modelo em Q4/Q5 na 3060 — provavelmente entrega tool use mais confiável que um 35B
   esmagado em 1 bit.
2. **Alugar GPU por 1–2 h para o 35B** (L40S/A6000 48 GB, ou A100 80 GB): com `--load-4bit`
   (QLoRA) e o dataset atual dá 3 épocas em ~1–2 h; custo típico US$ 1–4.
3. **Não** adianta treinar e re-quantizar o 35B para Q4_K_M se for rodar na 3060: Q4_K_M do
   35B-A3B tem ~20 GB, não cabe em 12 GB (só IQ1/IQ2, ou offload dos experts para CPU via
   llama.cpp — lento).

### Rodando na 3060 (modelo ≤8B)

```bash
pip install torch transformers trl peft datasets accelerate bitsandbytes

python3 train_lora.py \
  --model Qwen/Qwen3-8B \
  --data data \
  --out ~/lora-atomic-batch \
  --epochs 3 --rank 16 --max-seq-len 8192 --load-4bit
```

### Rodando numa GPU alugada (35B)

```bash
python3 train_lora.py \
  --model <org/Qwen4-35B-A3B> \
  --data data \
  --out ~/lora-atomic-batch \
  --epochs 3 --rank 16 --max-seq-len 16384 --load-4bit
```

## Exportar para GGUF (llama.cpp)

```bash
# merge do adapter no base (BF16; máquina com RAM/VRAM suficiente)
python3 - <<'PY'
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
base = AutoModelForCausalLM.from_pretrained("<org/Qwen...>", trust_remote_code=True,
                                             torch_dtype=torch.bfloat16, device_map="auto")
AutoTokenizer.from_pretrained("<org/Qwen...>", trust_remote_code=True).save_pretrained("merged")
PeftModel.from_pretrained(base, "~/lora-atomic-batch").merge_and_unload().save_pretrained("merged")
PY

python3 convert_hf_to_gguf.py merged --outtype f16 --outfile atomic-batch-f16.gguf
llama-quantize atomic-batch-f16.gguf atomic-batch-Q4_K_M.gguf Q4_K_M
```

## Observações

- O dataset é pequeno: ensina o formato/estilo de batching, não "raciocínio profundo". Use
  `--repeat-multi 2 --synthetic 48` para reforçar.
- O GGUF IQ1_S do Atomic não serve de base de treino — precisa do checkpoint HF original.
- Confirme que o chat template do modelo aceita `tools=` em `apply_chat_template`.
- O condicionamento por prompt equivalente (usado hoje no profile `atomic`, sem treino) está no
  `SOUL.md` do profile: seção "Tool-calling discipline".
- O builder aplica redação de segredos (`[REDACTED]`) em tokens com cara de chave/API token
  (ex.: `sk-...`, `ghp_...`, `AIza...`, strings alfanuméricas mistas ≥28 chars). IDs de
  tool calls não são redigidos (não são segredo). Se adicionar novas fontes, rode o scan do
  README antes de tornar o dataset público.
