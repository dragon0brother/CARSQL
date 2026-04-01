import sys
import os
import subprocess
import time
import json
import yaml

# ================== 🧪 DoRA 续训配置中心 ==================

BASE_MODEL = "Meta-Llama-3-8B-Instruct"
REAL_TRAIN_FILE = "train.jsonl"  # 注意：这里用了 fine_train_new
REAL_VALID_FILE = ""


RESUME_FROM_DIR = ""

EXPERIMENT_NAME = "v1_baseline_ctx8k_dora_continued"

CONFIG = {
    "max_seq_length": 8192,
    "batch_size": 5,
    "iters": 800,
    "learning_rate": 1e-5,
    "lora_rank": 32,
    "lora_layers": 16,
    "steps_per_eval": 100,
    "save_every": 200,
    "seed": 42
}


# =======================================================

def prepare_data_environment():
    print("🛠️  Preparing data links...")
    if not os.path.exists(REAL_TRAIN_FILE):
        print(f"❌ Error: Not found: {REAL_TRAIN_FILE}")
        sys.exit(1)

    if os.path.exists("train.jsonl"): os.remove("train.jsonl")
    os.symlink(REAL_TRAIN_FILE, "train.jsonl")

    target_valid = "valid.jsonl"
    if os.path.exists(target_valid): os.remove(target_valid)

    if os.path.exists(REAL_VALID_FILE):
        os.symlink(REAL_VALID_FILE, target_valid)
    else:
        with open(REAL_TRAIN_FILE, 'r') as f:
            first = f.readline()
        with open(target_valid, 'w') as f:
            f.write(first)


def find_adapter_file(folder_path):
    """
    自动查找文件夹里的权重文件
    """
    if not folder_path or not os.path.exists(folder_path):
        return None

    # 优先找 adapter_model.safetensors (HF格式)，其次找 old_adapters.safetensors (MLX格式)
    candidates = ["adapter_model.safetensors", "old_adapters.safetensors"]
    for c in candidates:
        p = os.path.join(folder_path, c)
        if os.path.exists(p):
            return p
    return None


def generate_yaml_config(output_adapter_path, resume_file):
    print("📝 Generating DoRA Continuation config...")

    yaml_data = {
        "model": BASE_MODEL,
        "train": True,
        "data": ".",
        "seed": CONFIG['seed'],

        "max_seq_length": CONFIG['max_seq_length'],
        "batch_size": CONFIG['batch_size'],
        "iters": CONFIG['iters'],
        "learning_rate": CONFIG['learning_rate'],
        "steps_per_eval": CONFIG['steps_per_eval'],
        "save_every": CONFIG['save_every'],

        # 新的保存路径
        "adapter_path": output_adapter_path,

        "grad_checkpoint": True,
        "num_layers": CONFIG['lora_layers'],

        "lora_parameters": {
            "rank": CONFIG['lora_rank'],
            "alpha": CONFIG['lora_rank'] * 2,
            "dropout": 0.05,
            "scale": 10.0,
            "use_dora": True  # ✅ 关键：续训必须保持 DoRA 开启
        }
    }

    # 关键：如果有旧权重，写入配置
    if resume_file:
        print(f"🔄 Resuming from DoRA weights: {resume_file}")
        yaml_data["resume_adapter_file"] = resume_file
    else:
        print("⚠️ Warning: No resume file found. Starting DoRA from scratch!")

    config_filename = f"config_{EXPERIMENT_NAME}.yaml"
    with open(config_filename, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False)

    return config_filename


def run_experiment():
    prepare_data_environment()

    # 1. 确定新输出目录
    output_path = f"adapters_{EXPERIMENT_NAME}_r{CONFIG['lora_rank']}"

    # 2. 寻找旧权重文件
    resume_file = find_adapter_file(RESUME_FROM_DIR)

    if not resume_file:
        print(f"❌ 错误：在 {RESUME_FROM_DIR} 中找不到 .safetensors 权重文件！无法续训。")
        return

    print("\n" + "=" * 60)
    print(f"🚀 Continuing DoRA Experiment")
    print(f"📥 Loading from: {resume_file}")
    print(f"💾 Saving to:  {output_path}")
    print(f"🔄 Steps:      {CONFIG['iters']} additional steps")
    print("=" * 60 + "\n")

    # 3. 生成配置
    config_file = generate_yaml_config(output_path, resume_file)

    cmd = [sys.executable, "-m", "mlx_lm.lora", "--config", config_file]

    try:
        subprocess.run(cmd, check=True)
        print(f"\n✅ DoRA Continuation Finished!")
        convert_to_peft_format(output_path, CONFIG['lora_rank'])
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training Failed: {e}")


def convert_to_peft_format(adapter_dir, rank):
    print("🔄 Standardizing adapter_config.json for DoRA...")
    config_path = os.path.join(adapter_dir, "adapter_config.json")

    if not os.path.exists(config_path): return

    with open(config_path, 'r') as f:
        data = json.load(f)

    data["base_model_name_or_path"] = BASE_MODEL
    data["peft_type"] = "LORA"
    data["task_type"] = "CAUSAL_LM"
    data["r"] = rank
    data["lora_alpha"] = rank * 2
    data["target_modules"] = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    # ✅ 关键修改：显式标记 use_dora，确保 HuggingFace PEFT 能正确识别为 DoRA
    data["use_dora"] = True

    with open(config_path, 'w') as f:
        json.dump(data, f, indent=2)

    w_path = os.path.join(adapter_dir, "old_adapters.safetensors")
    t_path = os.path.join(adapter_dir, "adapter_model.safetensors")
    if os.path.exists(w_path) and not os.path.exists(t_path):
        os.rename(w_path, t_path)

    print("✅ Ready for Inference.")


if __name__ == "__main__":
    try:
        import mlx_lm
        print(f"📦 mlx_lm version: {getattr(mlx_lm, '__version__', 'unknown')}")
    except ImportError:
        pass

    run_experiment()
