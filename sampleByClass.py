import json
import os
import random
import shutil


def sample_and_organize_by_class(
    json_folder,
    output_folder,
    class_labels,
    sample_count=30,
    image_folder=None,
    json_suffix=".json",
):
    """
    遍历所有 JSON 文件，根据预设的标注类别进行采样并分类整理

    参数:
        json_folder: JSON 标注文件夹路径
        output_folder: 输出文件夹路径
        class_labels: 要采样的标注类别列表，例如 ["a", "b", "c"]
        sample_count: 每个类别采样的图片数量，默认 30
        image_folder: 原始图片文件夹路径（如果与 JSON 不在同一目录）
        json_suffix: JSON 文件后缀
    """

    print(f"\n开始按类别采样并整理数据...")
    print(f"JSON 文件夹：{json_folder}")
    print(f"输出文件夹：{output_folder}")
    print(f"目标类别：{class_labels}")
    print(f"每类采样数：{sample_count}\n")

    # 检查 JSON 文件夹是否存在
    if not os.path.exists(json_folder):
        print(f"错误：JSON 文件夹不存在!")
        return

    # 如果未指定图片文件夹，默认与 JSON 同目录
    if image_folder is None:
        image_folder = json_folder

    # 为每个类别创建类别路径集合
    class_file_dict = {label: [] for label in class_labels}

    # 遍历所有 JSON 文件
    print("步骤 1: 遍历所有 JSON 文件，分类整理...")
    json_files = [f for f in os.listdir(json_folder) if f.endswith(json_suffix)]
    print(f"  找到 {len(json_files)} 个 JSON 文件")

    for json_filename in json_files:
        json_path = os.path.join(json_folder, json_filename)

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 获取所有标注的标签
            shapes = data.get("shapes", [])
            labels_in_file = set(shape.get("label") for shape in shapes)

            # 将文件路径添加到对应的类别集合中
            for label in class_labels:
                if label in labels_in_file:
                    class_file_dict[label].append(json_filename)

        except Exception as e:
            print(f"  读取文件失败 {json_filename}: {e}")

    # 打印各类别文件数量
    print("\n各类别文件数量统计:")
    for label in class_labels:
        print(f"  {label}: {len(class_file_dict[label])} 个文件")

    # 检查是否有类别文件不足
    for label in class_labels:
        if len(class_file_dict[label]) < sample_count:
            print(
                f"  ⚠ 警告：类别 '{label}' 只有 {len(class_file_dict[label])} 个文件，少于要求的 {sample_count} 个"
            )

    # 创建输出目录
    os.makedirs(output_folder, exist_ok=True)

    # 为每个类别创建子目录
    for label in class_labels:
        class_dir = os.path.join(output_folder, label)
        os.makedirs(class_dir, exist_ok=True)
        os.makedirs(os.path.join(class_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(class_dir, "labels"), exist_ok=True)

    print("\n步骤 2: 随机打乱并采样...")

    # 记录采样统计
    stats = {"success": {label: 0 for label in class_labels}, "failed": {label: 0 for label in class_labels}}

    # 对每个类别进行采样和移动
    for label in class_labels:
        print(f"\n处理类别：{label}")

        files = class_file_dict[label]
        if not files:
            print(f"  跳过：无文件")
            continue

        # 随机打乱
        random.shuffle(files)

        # 取前 N 个（如果不足则全部）
        selected_files = files[: min(sample_count, len(files))]
        print(f"  已选择 {len(selected_files)} 个文件")

        # 处理选中的文件
        for json_filename in selected_files:
            json_path = os.path.join(json_folder, json_filename)
            image_name_no_ext = os.path.splitext(json_filename)[0]

            # 查找对应的图片文件（支持多种扩展名）
            image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]
            image_path = None
            image_filename = None

            for ext in image_extensions:
                test_path = os.path.join(image_folder, f"{image_name_no_ext}{ext}")
                if os.path.exists(test_path):
                    image_path = test_path
                    image_filename = f"{image_name_no_ext}{ext}"
                    break

            try:
                # 移动 JSON 文件
                dst_json_path = os.path.join(output_folder, label, "labels", json_filename)
                shutil.copy2(json_path, dst_json_path)

                # 移动图片文件（如果找到）
                if image_path:
                    dst_image_path = os.path.join(output_folder, label, "images", image_filename)
                    shutil.copy2(image_path, dst_image_path)
                    print(f"  ✓ {json_filename} (图片：{image_filename})")
                else:
                    print(f"  ⚠ {json_filename} (未找到图片)")

                stats["success"][label] += 1

            except Exception as e:
                print(f"  ✗ {json_filename} 失败：{e}")
                stats["failed"][label] += 1

    # 输出统计信息
    print("\n" + "=" * 60)
    print("处理完成!")
    print("=" * 60)
    print("\n采样统计:")
    for label in class_labels:
        print(f"  {label}:")
        print(f"    成功：{stats['success'][label]} 个文件")
        print(f"    失败：{stats['failed'][label]} 个文件")

    print(f"\n输出目录：{output_folder}")
    print("目录结构:")
    print("  ├── <类别 a>/")
    print("  │   ├── images/")
    print("  │   └── labels/")
    print("  ├── <类别 b>/")
    print("  │   ├── images/")
    print("  │   └── labels/")
    print("  └── ...")
    print("=" * 60)


def sample_and_organize_by_class_v2(
    json_folder,
    output_folder,
    class_labels,
    sample_count=30,
    image_folder=None,
    json_suffix=".json",
    copy_mode=True,
):
    """
    增强版本：支持移动/复制模式，并生成采样报告

    参数:
        json_folder: JSON 标注文件夹路径
        output_folder: 输出文件夹路径
        class_labels: 要采样的标注类别列表，例如 ["a", "b", "c"]
        sample_count: 每个类别采样的图片数量，默认 30
        image_folder: 原始图片文件夹路径（如果与 JSON 不在同一目录）
        json_suffix: JSON 文件后缀
        copy_mode: True=复制，False=移动
    """

    print(f"\n开始按类别采样并整理数据 (增强版)...")
    print(f"JSON 文件夹：{json_folder}")
    print(f"输出文件夹：{output_folder}")
    print(f"目标类别：{class_labels}")
    print(f"每类采样数：{sample_count}")
    print(f"操作模式：{'复制' if copy_mode else '移动'}\n")

    # 检查 JSON 文件夹是否存在
    if not os.path.exists(json_folder):
        print(f"错误：JSON 文件夹不存在!")
        return

    # 如果未指定图片文件夹，默认与 JSON 同目录
    if image_folder is None:
        image_folder = json_folder

    # 为每个类别创建类别路径集合
    class_file_dict = {label: [] for label in class_labels}

    # 遍历所有 JSON 文件
    print("步骤 1: 遍历所有 JSON 文件，分类整理...")
    json_files = [f for f in os.listdir(json_folder) if f.endswith(json_suffix)]
    print(f"  找到 {len(json_files)} 个 JSON 文件")

    for json_filename in json_files:
        json_path = os.path.join(json_folder, json_filename)

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            # 获取所有标注的标签
            shapes = data.get("shapes", [])
            labels_in_file = set(shape.get("label") for shape in shapes)

            # 将文件路径添加到对应的类别集合中
            for label in class_labels:
                if label in labels_in_file:
                    class_file_dict[label].append(json_filename)

        except Exception as e:
            print(f"  读取文件失败 {json_filename}: {e}")

    # 打印各类别文件数量
    print("\n各类别文件数量统计:")
    for label in class_labels:
        print(f"  {label}: {len(class_file_dict[label])} 个文件")

    # 创建输出目录
    os.makedirs(output_folder, exist_ok=True)

    # 为每个类别创建子目录
    for label in class_labels:
        class_dir = os.path.join(output_folder, label)
        os.makedirs(class_dir, exist_ok=True)
        os.makedirs(os.path.join(class_dir, "images"), exist_ok=True)
        os.makedirs(os.path.join(class_dir, "labels"), exist_ok=True)

    print("\n步骤 2: 随机打乱并采样...")

    # 记录采样统计和采样列表
    stats = {"success": {label: 0 for label in class_labels}, "failed": {label: 0 for label in class_labels}}
    sampled_files = {label: [] for label in class_labels}

    # 对每个类别进行采样和移动
    for label in class_labels:
        print(f"\n处理类别：{label}")

        files = class_file_dict[label]
        if not files:
            print(f"  跳过：无文件")
            continue

        # 随机打乱
        random.shuffle(files)

        # 取前 N 个（如果不足则全部）
        selected_files = files[: min(sample_count, len(files))]
        print(f"  已选择 {len(selected_files)} 个文件")

        # 处理选中的文件
        for json_filename in selected_files:
            json_path = os.path.join(json_folder, json_filename)
            image_name_no_ext = os.path.splitext(json_filename)[0]

            # 查找对应的图片文件（支持多种扩展名）
            image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]
            image_path = None
            image_filename = None

            for ext in image_extensions:
                test_path = os.path.join(image_folder, f"{image_name_no_ext}{ext}")
                if os.path.exists(test_path):
                    image_path = test_path
                    image_filename = f"{image_name_no_ext}{ext}"
                    break

            try:
                # 复制/移动 JSON 文件
                dst_json_path = os.path.join(output_folder, label, "labels", json_filename)
                if copy_mode:
                    shutil.copy2(json_path, dst_json_path)
                else:
                    shutil.move(json_path, dst_json_path)

                # 复制/移动图片文件（如果找到）
                if image_path:
                    dst_image_path = os.path.join(output_folder, label, "images", image_filename)
                    if copy_mode:
                        shutil.copy2(image_path, dst_image_path)
                    else:
                        shutil.move(image_path, dst_image_path)
                    print(f"  ✓ {json_filename} (图片：{image_filename})")
                    sampled_files[label].append(
                        {"json": json_filename, "image": image_filename}
                    )
                else:
                    print(f"  ⚠ {json_filename} (未找到图片)")
                    sampled_files[label].append({"json": json_filename, "image": None})

                stats["success"][label] += 1

            except Exception as e:
                print(f"  ✗ {json_filename} 失败：{e}")
                stats["failed"][label] += 1

    # 生成采样报告
    report_path = os.path.join(output_folder, "sample_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "config": {
                    "json_folder": json_folder,
                    "image_folder": image_folder,
                    "class_labels": class_labels,
                    "sample_count": sample_count,
                    "copy_mode": copy_mode,
                },
                "stats": stats,
                "sampled_files": sampled_files,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\n采样报告已保存：{report_path}")

    # 输出统计信息
    print("\n" + "=" * 60)
    print("处理完成!")
    print("=" * 60)
    print("\n采样统计:")
    for label in class_labels:
        print(f"  {label}:")
        print(f"    成功：{stats['success'][label]} 个文件")
        print(f"    失败：{stats['failed'][label]} 个文件")

    print(f"\n输出目录：{output_folder}")
    print("目录结构:")
    print("  ├── <类别 a>/")
    print("  │   ├── images/")
    print("  │   └── labels/")
    print("  ├── <类别 b>/")
    print("  │   ├── images/")
    print("  │   └── labels/")
    print("  ├── ...")
    print("  └── sample_report.json")
    print("=" * 60)


def main():
    # ============ 配置区域 ============

    # JSON 标注文件夹路径
    json_folder = r"D:\PYTHON\pictures\动作识别\利茗-行为检测\seg\WIN_20260409_10_31_42_Pro-00.00.57.719-00.01.02.324-seg3\eval"

    # 图片文件夹路径（如果与 JSON 同目录，可设为 None）
    image_folder = None  # 或者指定具体路径 r"D:\PYTHON\pictures\动作识别\利茗 - 行为检测\images"

    # 输出文件夹路径
    output_folder = json_folder+"/sampled_output"

    # 要采样的标注类别列表
    class_labels = ['Bearing Installation','Bearing with Fixture','Center Hole Alignment','Empty Base','Gasket installation','Guide Rod Insertion','Guide Rod Pressing','Planetary Gear Assembly','Planetary Gear Rotation','Person']# 修改为你实际的类别名称

    # 每个类别采样的图片数量
    sample_count = 30

    # 操作模式：True=复制，False=移动
    copy_mode = False

    # ============ 执行 ============

    # 检查依赖
    try:
        import json
        import os
        import random
        import shutil
    except ImportError as e:
        print(f"错误：缺少依赖 - {e}")
        return

    # 执行采样
    sample_and_organize_by_class_v2(
        json_folder=json_folder,
        image_folder=image_folder,
        output_folder=output_folder,
        class_labels=class_labels,
        sample_count=sample_count,
        copy_mode=copy_mode,
    )


if __name__ == "__main__":
    main()
