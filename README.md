### 目标

基于 `data/train.en` 与 `data/train.zh`（逐行对齐），用 **Transformer（PyTorch `nn.Transformer`）** 训练一个**中英互译**模型，并提供**数据可视化**与**推理**脚本。

模型用单一参数集同时学习两种方向：源句子前加方向标记 **`<2en>` / `<2zh>`**，推理时切换标记即可。

### 环境

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 1) 数据可视化（可先跑）

```bash
python scripts/viz_data.py --data_dir data --out_dir runs/viz
```

会生成：
- `runs/viz/len_chars.png`
- `runs/viz/len_tokens.png`（若你先训练了 SentencePiece）

### 2) 训练 SentencePiece（joint vocab）

```bash
python scripts/train_spm.py --data_dir data --out_dir runs/exp1/spm --vocab_size 16000
```

生成：
- `runs/exp1/spm/spm.model`
- `runs/exp1/spm/spm.vocab`

### 3) 训练 Transformer

```bash
python scripts/train.py --config config.yaml
```

输出目录（默认 `runs/exp1`）：
- `ckpt_step_*.pt`
- `train_log.csv`

### 4) 训练曲线可视化

```bash
python scripts/viz_train.py --log runs/exp1/train_log.csv --out_dir runs/exp1
```

如果你希望 `viz_data.py` 也画 token 长度分布：

```bash
python scripts/viz_data.py --data_dir data --out_dir runs/viz --spm_model runs/exp1/spm/spm.model
```

### 5) 推理（中->英 / 英->中）

中->英：

```bash
python scripts/infer.py --work_dir runs/exp1 --direction zh2en --text "总统被刺杀。"
```

英->中：

```bash
python scripts/infer.py --work_dir runs/exp1 --direction en2zh --text "A president assassinated."
```


