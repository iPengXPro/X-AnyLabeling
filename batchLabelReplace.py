import json
import os
import copy

def batch_replace_labels(folder_path, start_num=1, end_num=20, label_mapping=None, prefix="", suffix=".json"):
    """
    批量替换JSON标注文件中的label
    
    参数:
        folder_path: 包含JSON文件的文件夹路径
        start_num: 起始文件编号
        end_num: 结束文件编号
        label_mapping: label替换映射字典,例如 {"old_label1": "new_label1", "old_label2": "new_label2"}
        prefix: 文件名前缀
        suffix: 文件后缀
    """
    
    # 默认替换映射
    if label_mapping is None:
        label_mapping = {
            "person": "human",
            "car": "vehicle"
        }
    
    print(f"\n开始批量替换label...")
    print(f"文件夹路径: {folder_path}")
    print(f"文件范围: {prefix}{start_num:05d} 到 {prefix}{end_num:05d}")
    print(f"替换规则: {label_mapping}\n")
    
    if not os.path.exists(folder_path):
        print(f"错误: 文件夹路径不存在!")
        return
    
    # 生成指定范围内的文件名
    target_files = []
    for i in range(start_num, end_num + 1):
        filename = f"{prefix}{i:05d}{suffix}"
        file_path = os.path.join(folder_path, filename)
        if os.path.exists(file_path):
            target_files.append(file_path)
    
    if not target_files:
        print(f"未找到符合条件的文件!")
        return
    
    print(f"找到 {len(target_files)} 个文件\n")
    
    # 处理所有目标文件
    success_count = 0
    fail_count = 0
    
    for file_path in target_files:
        filename = os.path.basename(file_path)
        print(f"处理文件: {filename}")
        
        try:
            # 读取JSON文件
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 替换shapes中的label
            replace_count = 0
            if 'shapes' in data:
                for shape in data['shapes']:
                    old_label = shape.get('label', '')
                    if old_label in label_mapping:
                        new_label = label_mapping[old_label]
                        shape['label'] = new_label
                        replace_count += 1
                        print(f"  - 替换: {old_label} -> {new_label}")
            
            # 保存修改后的文件
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            if replace_count > 0:
                print(f"  ✓ 成功替换 {replace_count} 个label,文件已保存")
            else:
                print(f"  - 未找到需要替换的label")
            
            success_count += 1
            
        except Exception as e:
            print(f"  ✗ 处理文件时出错: {e}")
            fail_count += 1
        
        print()
    
    # 输出统计信息
    print("=" * 50)
    print(f"处理完成!")
    print(f"成功: {success_count} 个文件")
    print(f"失败: {fail_count} 个文件")
    print(f"总计: {len(target_files)} 个文件")
    print("=" * 50)


def main():
    # 设置文件夹路径
    folder_path = r"D:\PYTHON\pictures\动作识别\利茗-行为检测\2026_04_20\114049_to_114109\cropped_images3"
    
    # 设置文件范围和命名规则
    start_num = 273       # 起始编号
    end_num = 336        # 结束编号
    prefix = "20260420145016-"         # 文件名前缀,例如 "251021-v1-"
    suffix = ".json"    # 文件后缀
    
    # 设置label替换规则 (修改为你需要的替换规则)
    label_mapping = {
        # 示例: "旧标签名": "新标签名"
        "Empty Fixture": "Bearing with Fixture",
        # "Center Hole Alignment": "Planetary Gear Assembly",
        # "Bearing Installation": "Gasket installation",
        # "Guide Rod Insertion": "Center Hole Alignment",
        # "dog": "animal"
    }
    
    # 如果label_mapping为空,提示用户输入
    if not label_mapping:
        print("请在脚本中配置label_mapping替换规则!")
        print("格式: {\"旧标签名\": \"新标签名\"}")
        return
    
    # 执行批量替换
    batch_replace_labels(folder_path, start_num, end_num, label_mapping, prefix, suffix)


if __name__ == "__main__":
    main()
