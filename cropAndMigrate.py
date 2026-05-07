import json
import os
import cv2
import copy
import numpy as np
from PIL import Image

SUPPORTED_IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp']


def crop_and_migrate_full(
    image_folder,
    json_folder,
    output_image_folder,
    output_json_folder,
    crop_box,
    image_ext=None,  # 自动检测图片扩展名，如果指定则只处理该类型
    json_prefix="",
    json_suffix=".json"
):
    """
    裁剪图片并迁移标注 - 全量版本：自动扫描文件夹中的所有图片和标注文件

    参数:
        image_folder: 原始图片文件夹路径
        json_folder: 原始标注 JSON 文件夹路径
        output_image_folder: 裁剪后图片保存路径
        output_json_folder: 裁剪后标注 JSON 保存路径
        crop_box: 裁剪框 [x1, y1, x2, y2] (左上角和右下角坐标)
        image_ext: 图片文件扩展名，None 表示自动检测所有支持的类型
        json_prefix: JSON 文件名前缀
        json_suffix: JSON 文件后缀
    """

    print(f"\n开始全量裁剪并迁移标注...")
    print(f"图片文件夹：{image_folder}")
    print(f"标注文件夹：{json_folder}")
    print(f"输出图片文件夹：{output_image_folder}")
    print(f"输出标注文件夹：{output_json_folder}")
    print(f"裁剪框：{crop_box}\n")

    # 创建输出目录
    os.makedirs(output_image_folder, exist_ok=True)
    os.makedirs(output_json_folder, exist_ok=True)

    # 解析裁剪框坐标
    x1, y1, x2, y2 = crop_box
    crop_width = x2 - x1
    crop_height = y2 - y1

    print(f"裁剪区域：左上角 ({x1}, {y1}), 右下角 ({x2}, {y2})")
    print(f"裁剪尺寸：{crop_width} x {crop_height}\n")

    # 收集所有图片文件
    image_files = []
    if os.path.exists(image_folder):
        for filename in os.listdir(image_folder):
            # 检查扩展名
            file_ext = os.path.splitext(filename)[1].lower()
            if image_ext:
                # 指定了扩展名，只处理该类型
                if file_ext == image_ext.lower():
                    image_files.append(filename)
            else:
                # 自动检测所有支持的类型
                if file_ext in SUPPORTED_IMAGE_EXTS:
                    image_files.append(filename)

    # 按文件名排序
    image_files.sort()

    if not image_files:
        print(f"错误：在 {image_folder} 中未找到图片文件!")
        return

    print(f"找到 {len(image_files)} 张图片\n")

    # 统计信息
    success_count = 0
    fail_count = 0
    skip_count = 0
    no_label_count = 0

    # 处理所有图片文件
    for image_filename in image_files:
        # 构建对应的 JSON 文件名
        image_name_no_ext = os.path.splitext(image_filename)[0]

        # 尝试多种可能的 JSON 命名方式
        possible_json_names = [
            f"{image_name_no_ext}{json_suffix}",  # 与图片同名
            f"{json_prefix}{image_name_no_ext}{json_suffix}",  # 带前缀
        ]

        json_path = None
        for json_name in possible_json_names:
            test_path = os.path.join(json_folder, json_name)
            if os.path.exists(test_path):
                json_path = test_path
                break

        image_path = os.path.join(image_folder, image_filename)

        print(f"处理文件：{image_filename}")

        # 检查图片文件是否存在
        if not os.path.exists(image_path):
            print(f"  ⚠ 图片文件不存在，跳过")
            skip_count += 1
            continue

        try:
            # 读取图片 (支持中文路径)
            img_array = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is None:
                print(f"  ✗ 图片读取失败")
                fail_count += 1
                continue

            img_height, img_width = img.shape[:2]
            print(f"  原图尺寸：{img_width}x{img_height}")

            # 计算实际裁剪框 (确保在图片范围内)
            actual_x1 = max(0, min(x1, img_width))
            actual_y1 = max(0, min(y1, img_height))
            actual_x2 = max(0, min(x2, img_width))
            actual_y2 = max(0, min(y2, img_height))

            if actual_x1 >= actual_x2 or actual_y1 >= actual_y2:
                print(f"  ⚠ 裁剪框无效，跳过")
                skip_count += 1
                continue

            # 裁剪图片 (numpy 索引：[y 起始:y 结束，x 起始:x 结束])
            cropped_img = img[actual_y1:actual_y2, actual_x1:actual_x2]
            cropped_height, cropped_width = cropped_img.shape[:2]
            print(f"  裁剪框：({actual_x1},{actual_y1}) -> ({actual_x2},{actual_y2})")
            print(f"  裁剪后尺寸：{cropped_width}x{cropped_height}")

            # 保存裁剪后的图片 (支持中文路径)
            output_image_path = os.path.join(output_image_folder, image_filename)
            save_ext = image_ext if image_ext else os.path.splitext(image_filename)[1]
            cv2.imencode(save_ext, cropped_img)[1].tofile(output_image_path)
            print(f"  ✓ 已保存裁剪图片：{image_filename}")

            # 查找标注文件
            has_json = json_path is not None and os.path.exists(json_path)
            if not has_json:
                # 尝试在图片文件夹中查找
                json_path_alt = os.path.join(image_folder, f"{image_name_no_ext}{json_suffix}")
                if os.path.exists(json_path_alt):
                    json_path = json_path_alt
                    has_json = True

            if not has_json:
                print(f"  ⚠ 未找到对应的标注文件，跳过")
                no_label_count += 1
                skip_count += 1
                continue

            # 读取并迁移标注
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)

            # 创建新的标注数据 (完整复制原始数据)
            new_json_data = copy.deepcopy(json_data)

            # 迁移 shapes - 只修改坐标，保留所有其他信息
            for shape in new_json_data.get('shapes', []):
                shape_type = shape.get('shape_type', 'rectangle')
                points = shape.get('points', [])

                if shape_type == 'rectangle' and len(points) == 4:
                    # 矩形框：4 个角点坐标 [左上，右上，右下，左下]
                    new_points = []
                    for pt in points:
                        new_pt = [pt[0] - actual_x1, pt[1] - actual_y1]
                        new_points.append(new_pt)
                    shape['points'] = new_points

                elif shape_type == 'rectangle' and len(points) == 2:
                    # 矩形框 (两点格式): [左上角，右下角]
                    pt1 = points[0]
                    pt2 = points[1]
                    new_pt1 = [pt1[0] - actual_x1, pt1[1] - actual_y1]
                    new_pt2 = [pt2[0] - actual_x1, pt2[1] - actual_y1]
                    shape['points'] = [new_pt1, new_pt2]

                elif shape_type == 'polygon' or shape_type == 'linestrip':
                    # 多边形或线条
                    new_points = []
                    for pt in points:
                        new_pt = [pt[0] - actual_x1, pt[1] - actual_y1]
                        new_points.append(new_pt)
                    shape['points'] = new_points

                elif shape_type == 'circle':
                    # 圆形：[center_x, center_y], [radius_point_x, radius_point_y]
                    center = points[0]
                    radius_pt = points[1]
                    new_center = [center[0] - actual_x1, center[1] - actual_y1]
                    new_radius_pt = [radius_pt[0] - actual_x1, radius_pt[1] - actual_y1]
                    shape['points'] = [new_center, new_radius_pt]

                elif shape_type == 'point':
                    # 点
                    pt = points[0]
                    new_pt = [pt[0] - actual_x1, pt[1] - actual_y1]
                    shape['points'] = [new_pt]

            # 更新图像尺寸信息
            new_json_data['imageWidth'] = cropped_width
            new_json_data['imageHeight'] = cropped_height
            new_json_data['imagePath'] = image_filename

            # 保存新的标注文件
            output_json_path = os.path.join(output_json_folder, f"{image_name_no_ext}{json_suffix}")
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(new_json_data, f, indent=2, ensure_ascii=False)

            print(f"  ✓ 已保存标注文件 (迁移 {len(new_json_data['shapes'])} 个标注)")
            success_count += 1

        except Exception as e:
            print(f"  ✗ 处理失败：{e}")
            fail_count += 1

        print()

    # 输出统计信息
    print("=" * 60)
    print(f"处理完成!")
    print(f"成功：{success_count} 个文件")
    print(f"失败：{fail_count} 个文件")
    print(f"跳过：{skip_count} 个文件 (其中无标注文件：{no_label_count})")
    print(f"总计：{len(image_files)} 个文件")
    print("=" * 60)


def crop_and_migrate(
    image_folder,
    json_folder,
    output_image_folder,
    output_json_folder,
    crop_box,
    start_num=1,
    end_num=20,
    image_prefix="",
    image_ext=".jpg",
    json_prefix="",
    json_suffix=".json"
):
    """
    裁剪图片并迁移标注

    参数:
        image_folder: 原始图片文件夹路径
        json_folder: 原始标注 JSON 文件夹路径
        output_image_folder: 裁剪后图片保存路径
        output_json_folder: 裁剪后标注 JSON 保存路径
        crop_box: 裁剪框 [x1, y1, x2, y2] (左上角和右下角坐标)
        start_num: 起始文件编号
        end_num: 结束文件编号
        image_prefix: 图片文件名前缀
        image_ext: 图片文件扩展名
        json_prefix: JSON 文件名前缀
        json_suffix: JSON 文件后缀
    """

    print(f"\n开始裁剪并迁移标注...")
    print(f"图片文件夹：{image_folder}")
    print(f"标注文件夹：{json_folder}")
    print(f"输出图片文件夹：{output_image_folder}")
    print(f"输出标注文件夹：{output_json_folder}")
    print(f"裁剪框：{crop_box}")
    print(f"文件范围：{start_num:05d} 到 {end_num:05d}\n")

    # 创建输出目录
    os.makedirs(output_image_folder, exist_ok=True)
    os.makedirs(output_json_folder, exist_ok=True)

    # 解析裁剪框坐标
    x1, y1, x2, y2 = crop_box
    crop_width = x2 - x1
    crop_height = y2 - y1

    print(f"裁剪区域：左上角 ({x1}, {y1}), 右下角 ({x2}, {y2})")
    print(f"裁剪尺寸：{crop_width} x {crop_height}\n")

    # 统计信息
    success_count = 0
    fail_count = 0
    skip_count = 0

    # 处理指定范围的文件
    for i in range(start_num, end_num + 1):
        # 生成文件名
        num_str = f"{i:05d}"
        image_filename = f"{image_prefix}{num_str}{image_ext}"
        json_filename = f"{json_prefix}{num_str}{json_suffix}"

        image_path = os.path.join(image_folder, image_filename)
        json_path = os.path.join(json_folder, json_filename)

        print(f"处理文件：{image_filename}")

        # 检查图片文件是否存在
        if not os.path.exists(image_path):
            print(f"  ⚠ 图片文件不存在，跳过")
            skip_count += 1
            continue

        try:
            # 读取图片 (支持中文路径)
            img_array = np.fromfile(image_path, dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is None:
                print(f"  ✗ 图片读取失败")
                fail_count += 1
                continue

            img_height, img_width = img.shape[:2]
            print(f"  原图尺寸：{img_width}x{img_height}")

            # 计算实际裁剪框 (确保在图片范围内)
            actual_x1 = max(0, min(x1, img_width))
            actual_y1 = max(0, min(y1, img_height))
            actual_x2 = max(0, min(x2, img_width))
            actual_y2 = max(0, min(y2, img_height))

            if actual_x1 >= actual_x2 or actual_y1 >= actual_y2:
                print(f"  ⚠ 裁剪框无效，跳过")
                skip_count += 1
                continue

            # 裁剪图片 (numpy 索引：[y 起始:y 结束，x 起始:x 结束])
            cropped_img = img[actual_y1:actual_y2, actual_x1:actual_x2]
            cropped_height, cropped_width = cropped_img.shape[:2]
            print(f"  裁剪框：({actual_x1},{actual_y1}) -> ({actual_x2},{actual_y2})")
            print(f"  裁剪后尺寸：{cropped_width}x{cropped_height}")

            # 保存裁剪后的图片 (支持中文路径)
            output_image_path = os.path.join(output_image_folder, image_filename)
            cv2.imencode(image_ext, cropped_img)[1].tofile(output_image_path)
            print(f"  ✓ 已保存裁剪图片：{image_filename}")

            # 读取并迁移标注
            with open(json_path, 'r', encoding='utf-8') as f:
                json_data = json.load(f)

            # 创建新的标注数据 (完整复制原始数据)
            new_json_data = copy.deepcopy(json_data)

            # 迁移 shapes - 只修改坐标，保留所有其他信息
            for shape in new_json_data.get('shapes', []):
                shape_type = shape.get('shape_type', 'rectangle')
                points = shape.get('points', [])

                if shape_type == 'rectangle' and len(points) == 4:
                    # 矩形框：4 个角点坐标 [左上，右上，右下，左下]
                    new_points = []
                    for pt in points:
                        new_pt = [pt[0] - actual_x1, pt[1] - actual_y1]
                        new_points.append(new_pt)
                    shape['points'] = new_points

                elif shape_type == 'rectangle' and len(points) == 2:
                    # 矩形框 (两点格式): [左上角，右下角]
                    pt1 = points[0]
                    pt2 = points[1]
                    new_pt1 = [pt1[0] - actual_x1, pt1[1] - actual_y1]
                    new_pt2 = [pt2[0] - actual_x1, pt2[1] - actual_y1]
                    shape['points'] = [new_pt1, new_pt2]

                elif shape_type == 'polygon' or shape_type == 'linestrip':
                    # 多边形或线条
                    new_points = []
                    for pt in points:
                        new_pt = [pt[0] - actual_x1, pt[1] - actual_y1]
                        new_points.append(new_pt)
                    shape['points'] = new_points

                elif shape_type == 'circle':
                    # 圆形：[center_x, center_y], [radius_point_x, radius_point_y]
                    center = points[0]
                    radius_pt = points[1]
                    new_center = [center[0] - actual_x1, center[1] - actual_y1]
                    new_radius_pt = [radius_pt[0] - actual_x1, radius_pt[1] - actual_y1]
                    shape['points'] = [new_center, new_radius_pt]

                elif shape_type == 'point':
                    # 点
                    pt = points[0]
                    new_pt = [pt[0] - actual_x1, pt[1] - actual_y1]
                    shape['points'] = [new_pt]

            # 更新图像尺寸信息
            new_json_data['imageWidth'] = cropped_width
            new_json_data['imageHeight'] = cropped_height
            new_json_data['imagePath'] = image_filename

            # 保存新的标注文件
            output_json_path = os.path.join(output_json_folder, json_filename)
            with open(output_json_path, 'w', encoding='utf-8') as f:
                json.dump(new_json_data, f, indent=2, ensure_ascii=False)

            print(f"  ✓ 已保存标注文件：{json_filename} (迁移 {len(new_json_data['shapes'])} 个标注)")
            success_count += 1

        except Exception as e:
            print(f"  ✗ 处理失败：{e}")
            fail_count += 1

        print()

    # 输出统计信息
    print("=" * 60)
    print(f"处理完成!")
    print(f"成功：{success_count} 个文件")
    print(f"失败：{fail_count} 个文件")
    print(f"跳过：{skip_count} 个文件")
    print(f"总计：{end_num - start_num + 1} 个文件")
    print("=" * 60)


def main():
    # ============ 配置区域 ============

    # 原始图片和标注路径
    image_folder = r"F:\图片\NG\20260427_155354_2267-中心孔-导引棒\video\155354_to_155414"
    json_folder = image_folder

    # 输出路径
    output_image_folder = image_folder+"/cropped"
    output_json_folder = output_image_folder
    os.makedirs(output_image_folder, exist_ok=True)
    os.makedirs(output_json_folder, exist_ok=True)
    # 裁剪框坐标 [x1, y1, x2, y2]
    # x1, y1: 左上角坐标
    # x2, y2: 右下角坐标
    crop_box = [350, 106, 1027, 706]  # 修改为你需要的裁剪框

    # 文件范围（仅用于范围版本）
    start_num = 501
    end_num = 1500

    # 文件命名规则（仅用于范围版本）
    image_prefix = "20260416154029-"      # 图片前缀，例如 "img_"
    image_ext = ".jpg"     # 图片扩展名
    json_prefix = image_prefix       # JSON 前缀
    json_suffix = ".json"  # JSON 后缀

    # ============ 执行 ============

    # 检查依赖
    try:
        import cv2
        import numpy as np
    except ImportError:
        print("错误：未安装 opencv-python 或 numpy,请先安装:")
        print("pip install opencv-python numpy")
        return

    try:
        from PIL import Image
    except ImportError:
        print("错误：未安装 Pillow,请先安装:")
        print("pip install Pillow")
        return

    # ==================== 选择执行模式 ====================

    # 模式 1: 全量裁剪 - 自动扫描文件夹中的所有图片和标注文件（推荐）
    crop_and_migrate_full(
        image_folder=image_folder,
        json_folder=json_folder,
        output_image_folder=output_image_folder,
        output_json_folder=output_json_folder,
        crop_box=crop_box,
        image_ext=None,        # None 表示自动检测所有支持的图片类型
        json_suffix=".json"
    )

    # 模式 2: 范围裁剪 - 按指定编号范围和前缀处理文件
    # crop_and_migrate(
    #     image_folder=image_folder,
    #     json_folder=json_folder,
    #     output_image_folder=output_image_folder,
    #     output_json_folder=output_json_folder,
    #     crop_box=crop_box,
    #     start_num=start_num,
    #     end_num=end_num,
    #     image_prefix=image_prefix,
    #     image_ext=image_ext,
    #     json_prefix=json_prefix,
    #     json_suffix=json_suffix
    # )


if __name__ == "__main__":
    main()
