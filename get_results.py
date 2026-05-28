import os
import re
import pandas as pd

def extract_and_format_metrics_grouped(log_folder, model_groups, output_csv=None):
    pattern = re.compile(r"(?:'?)((?:Accuracy)|(?:Rouge-L f))(?:'?)\s*:\s*(?:np\.float64\()?([0-9.]+)")

    final_rows = []
    task_set = set()

    # First pass: collect task names
    for file_name in os.listdir(log_folder):
        if not file_name.endswith(".log"):
            continue
        task_set.add(file_name.replace(".log", ""))
    task_columns = sorted(task_set)
    header = ["Method"] + task_columns

    for group, model_list in model_groups.items():
        block_rows = []
        scores_dict = {}

        for file_name in os.listdir(log_folder):
            if not file_name.endswith(".log"):
                continue
            task = file_name.replace(".log", "")
            file_path = os.path.join(log_folder, file_name)

            try:
                with open(file_path, "r") as f:
                    lines = f.readlines()

                    for line in reversed(lines):  # 从尾往前扫描
                        for model in model_list:
                            if line.startswith(model):
                                match = pattern.search(line)
                                if match:
                                    score = round(float(match.group(2)), 6)
                                    simplified_name = model.replace("new_eval_", "").replace(f"_{group}_v1.5", "")
                                    if simplified_name not in scores_dict:
                                        scores_dict[simplified_name] = {}
                                    if task not in scores_dict[simplified_name]:
                                        scores_dict[simplified_name][task] = score
            except Exception as e:
                print(f"Error reading {file_path}: {e}")

        # Add section header
        final_rows.append([f"LLaVA-v1.5-{group}"] + ["-"] * len(task_columns))

        # Add all models under this group
        for model_name, task_scores in scores_dict.items():
            row = [model_name]
            for task in task_columns:
                row.append(task_scores.get(task, "-"))  # Fill with '-' if missing
            final_rows.append(row)

    # Final DataFrame
    final_df = pd.DataFrame(final_rows, columns=header)

    if output_csv:
        final_df.to_csv(output_csv, index=False)

    return final_df



# === CONFIG ===
# Resolve paths relative to this file so the script is portable.
_HERE = os.path.dirname(os.path.abspath(__file__))
log_folder = os.path.join(_HERE, "logs")
target_7b_models = [
    "new_eval_original_original_7b_v1.5",
    "new_eval_future_original_7b_v1.5",
    "new_eval_future_v2v_original_7b_v1.5",
    "new_eval_future_v2t_original_7b_v1.5",
    "new_eval_future_kernel_7b_v1.5",
    "new_eval_future_v2v_kernel_7b_v1.5",
    "new_eval_future_v2t_kernel_7b_v1.5",
]
target_13b_models = [
    "new_eval_original_original_13b_v1.5",
    "new_eval_future_original_13b_v1.5",
    "new_eval_future_v2v_original_13b_v1.5",
    "new_eval_future_v2t_original_13b_v1.5",
    "new_eval_future_kernel_13b_v1.5",
    "new_eval_future_v2v_kernel_13b_v1.5",
    "new_eval_future_v2t_kernel_13b_v1.5",
]
model_groups = {"7b": target_7b_models, "13b": target_13b_models}
output_csv_path = os.path.join(_HERE, "results", "grouped_log_metrics_table.csv")

# === RUN ===
df = extract_and_format_metrics_grouped(log_folder, model_groups, output_csv_path)
print("✅ Grouped table exported.")
print(df)
