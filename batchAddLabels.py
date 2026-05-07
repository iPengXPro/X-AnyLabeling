import json
import os
import copy


def batch_add_labels_from_first(
    folder_path,
    start_num=1,
    end_num=20,
    target_label="",
    prefix="",
    suffix=".json",
    skip_first=False,
):
    """
    从指定编号范围的第一张图中选取某个标签类别，把该类的所有标注添加到之后的所有标注中

    参数:
        folder_path: 包含 JSON 文件的文件夹路径
        start_num: 起始文件编号
        end_num: 结束文件编号
        target_label: 要复制的目标标签类别名称
        prefix: 文件名前缀
        suffix: 文件后缀
        skip_first: 是否跳过第一个文件（不添加标注到第一个文件）
    """

    print(f"\n开始批量添加标签...")
    print(f"文件夹路径：{folder_path}")
    print(f"文件范围：{prefix}{start_num:05d} 到 {prefix}{end_num:05d}")
    print(f"目标标签：{target_label}")
    print(f"跳过第一个文件：{'是' if skip_first else '否'}\n")

    if not os.path.exists(folder_path):
        print(f"错误：文件夹路径不存在!")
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

    if len(target_files) < 2:
        print(f"至少需要 2 个文件才能执行此操作!")
        return

    print(f"找到 {len(target_files)} 个文件\n")

    # 读取第一个文件作为模板源
    first_file = target_files[0]
    print(f"使用第一个文件作为模板源：{os.path.basename(first_file)}")

    try:
        with open(first_file, "r", encoding="utf-8") as f:
            first_data = json.load(f)
    except Exception as e:
        print(f"读取第一个文件失败：{e}")
        return

    # 从第一个文件中提取目标标签的所有标注
    label_templates = []
    for shape in first_data.get("shapes", []):
        if shape.get("label") == target_label:
            label_templates.append(copy.deepcopy(shape))

    if not label_templates:
        print(f"在第一个文件中未找到标签为 '{target_label}' 的标注")
        return

    print(f"成功提取 {len(label_templates)} 个 '{target_label}' 标注模板\n")

    # 处理目标文件（从第二个开始，或者全部如果 skip_first=False）
    process_files = target_files[1:] if skip_first else target_files

    success_count = 0
    fail_count = 0

    for file_path in process_files:
        filename = os.path.basename(file_path)
        print(f"处理文件：{filename}")

        try:
            # 读取当前文件
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 统计当前文件中已存在的目标标签数量
            existing_count = sum(
                1 for shape in data.get("shapes", [])
                if shape.get("label") == target_label
            )

            # 添加模板标注（跳过第一个文件时，第一个文件本身不添加）
            added_count = 0
            for template in label_templates:
                # 检查是否已存在相同的标注（可选，根据需求调整）
                is_duplicate = False
                for existing_shape in data.get("shapes", []):
                    if (
                        existing_shape.get("label") == template.get("label")
                        and existing_shape.get("points") == template.get("points")
                    ):
                        is_duplicate = True
                        break

                if not is_duplicate:
                    data["shapes"].append(copy.deepcopy(template))
                    added_count += 1

            # 保存修改后的文件
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print(
                f"  - 原有 {existing_count} 个 '{target_label}'，新增 {added_count} 个"
            )
            print(f"  ✓ 文件已更新")

            success_count += 1

        except Exception as e:
            print(f"  ✗ 处理文件时出错：{e}")
            fail_count += 1

        print()

    # 输出统计信息
    print("=" * 50)
    print(f"处理完成!")
    print(f"成功：{success_count} 个文件")
    print(f"失败：{fail_count} 个文件")
    print(f"总计：{len(process_files)} 个文件")
    print("=" * 50)


def batch_add_labels_custom_range(
    folder_path,
    start_num=1,
    end_num=20,
    target_label="",
    prefix="",
    suffix=".json",
    skip_existing=False,
):
    """
    从指定编号范围的第一张图中选取某个标签类别，把该类的所有标注添加到之后的所有标注中
    （自定义版本，支持跳过已存在该标签的文件）

    参数:
        folder_path: 包含 JSON 文件的文件夹路径
        start_num: 起始文件编号
        end_num: 结束文件编号
        target_label: 要复制的目标标签类别名称
        prefix: 文件名前缀
        suffix: 文件后缀
        skip_existing: 是否跳过已包含目标标签的文件
    """

    print(f"\n开始批量添加标签（自定义版本）...")
    print(f"文件夹路径：{folder_path}")
    print(f"文件范围：{prefix}{start_num:05d} 到 {prefix}{end_num:05d}")
    print(f"目标标签：{target_label}")
    print(f"跳过已有标签文件：{'是' if skip_existing else '否'}\n")

    if not os.path.exists(folder_path):
        print(f"错误：文件夹路径不存在!")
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

    if len(target_files) < 2:
        print(f"至少需要 2 个文件才能执行此操作!")
        return

    print(f"找到 {len(target_files)} 个文件\n")

    # 读取第一个文件作为模板源
    first_file = target_files[0]
    print(f"使用第一个文件作为模板源：{os.path.basename(first_file)}")

    try:
        with open(first_file, "r", encoding="utf-8") as f:
            first_data = json.load(f)
    except Exception as e:
        print(f"读取第一个文件失败：{e}")
        return

    # 从第一个文件中提取目标标签的所有标注
    label_templates = []
    for shape in first_data.get("shapes", []):
        if shape.get("label") == target_label:
            label_templates.append(copy.deepcopy(shape))

    if not label_templates:
        print(f"在第一个文件中未找到标签为 '{target_label}' 的标注")
        return

    print(f"成功提取 {len(label_templates)} 个 '{target_label}' 标注模板\n")

    # 处理目标文件（从第二个开始）
    process_files = target_files[1:]

    success_count = 0
    fail_count = 0
    skipped_count = 0

    for file_path in process_files:
        filename = os.path.basename(file_path)
        print(f"处理文件：{filename}")

        try:
            # 读取当前文件
            with open(file_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 统计当前文件中已存在的目标标签数量
            existing_count = sum(
                1 for shape in data.get("shapes", [])
                if shape.get("label") == target_label
            )

            # 如果文件已有目标标签且设置了跳过
            if skip_existing and existing_count > 0:
                print(f"  - 已存在 {existing_count} 个 '{target_label}'，跳过")
                skipped_count += 1
                continue

            # 添加模板标注
            added_count = 0
            for template in label_templates:
                # 检查是否已存在相同的标注
                is_duplicate = False
                for existing_shape in data.get("shapes", []):
                    if (
                        existing_shape.get("label") == template.get("label")
                        and existing_shape.get("points") == template.get("points")
                    ):
                        is_duplicate = True
                        break

                if not is_duplicate:
                    data["shapes"].append(copy.deepcopy(template))
                    added_count += 1

            # 保存修改后的文件
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)

            print(
                f"  - 原有 {existing_count} 个 '{target_label}'，新增 {added_count} 个"
            )
            print(f"  ✓ 文件已更新")

            success_count += 1

        except Exception as e:
            print(f"  ✗ 处理文件时出错：{e}")
            fail_count += 1

        print()

    # 输出统计信息
    print("=" * 50)
    print(f"处理完成!")
    print(f"成功：{success_count} 个文件")
    print(f"跳过：{skipped_count} 个文件")
    print(f"失败：{fail_count} 个文件")
    print(f"总计：{len(process_files)} 个文件")
    print("=" * 50)


def main():
    # ==================== 配置区域 ====================

    # 设置文件夹路径
    folder_path = r"D:\PYTHON\pictures\动作识别\利茗-行为检测\2026_04_20\114332_to_114352\cropped"

    # 设置文件范围和命名规则
    start_num = 378       # 起始编号
    end_num = 599       # 结束编号
    prefix = "20260421105508-"         # 文件名前缀，例如 "251021-v1-"
    suffix = ".json"    # 文件后缀

    # 设置要复制的标签名称（从第一个文件中提取该标签的所有标注）
    target_label = "Hammer"

    # 高级选项
    skip_first = True       # 是否跳过第一个文件（不添加标注到第一个文件）
    skip_existing = True   # 是否跳过已包含目标标签的文件

    # ==================== 配置结束 ====================

    # 检查配置
    if not target_label:
        print("请设置 target_label 参数!")
        return

    # 执行批量添加
    batch_add_labels_from_first(
        folder_path=folder_path,
        start_num=start_num,
        end_num=end_num,
        target_label=target_label,
        prefix=prefix,
        suffix=suffix,
        skip_first=skip_first,
    )

    # 或者使用自定义版本
    # batch_add_labels_custom_range(
    #     folder_path=folder_path,
    #     start_num=start_num,
    #     end_num=end_num,
    #     target_label=target_label,
    #     prefix=prefix,
    #     suffix=suffix,
    #     skip_existing=skip_existing,
    # )


if __name__ == "__main__":
    main()
