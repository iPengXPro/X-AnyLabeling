#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
检测YOLO数据集中损坏/异常的图片文件
使用OS级stderr重定向捕获libjpeg C库警告
"""

import os
import sys
import cv2
import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed


def check_jpeg_with_stderr_capture(filepath):
    """通过重定向OS级stderr捕获cv2.imread的libjpeg警告"""
    # 创建临时文件来捕获stderr
    with tempfile.NamedTemporaryFile(mode='w+', suffix='.txt', delete=False) as tmp:
        tmp_path = tmp.name

    try:
        # 保存原始stderr
        original_stderr_fd = os.dup(2)
        # 重定向stderr到临时文件
        tmp_fd = os.open(tmp_path, os.O_WRONLY)
        os.dup2(tmp_fd, 2)
        os.close(tmp_fd)

        # 执行cv2.imread（警告会写入临时文件）
        img = cv2.imread(filepath)

        # 恢复原始stderr
        os.dup2(original_stderr_fd, 2)
        os.close(original_stderr_fd)

        # 读取捕获的stderr内容
        with open(tmp_path, 'r', encoding='utf-8', errors='ignore') as f:
            stderr_content = f.read()

        # 检查是否有Corrupt JPEG警告
        if 'Corrupt JPEG' in stderr_content or 'extraneous bytes' in stderr_content:
            lines = stderr_content.strip().split('\n')
            warning_msg = lines[0] if lines else stderr_content.strip()
            return False, img, warning_msg

        return True, img, None

    except Exception as e:
        # 确保恢复stderr
        try:
            os.dup2(original_stderr_fd, 2)
            os.close(original_stderr_fd)
        except:
            pass
        return False, None, str(e)
    finally:
        # 清理临时文件
        try:
            os.unlink(tmp_path)
        except:
            pass


def check_single_file(filepath):
    """检查单个图片文件"""
    filepath_str = str(filepath)

    # JPEG文件检查libjpeg警告
    if filepath_str.lower().endswith(('.jpg', '.jpeg')):
        is_valid, img, error = check_jpeg_with_stderr_capture(filepath)
        if not is_valid:
            if error and ('Corrupt JPEG' in error or 'extraneous bytes' in error):
                return str(filepath), f"[JPEG警告] {error}"
            elif img is None:
                return str(filepath), f"[CV2] cv2.imread返回None"
        if img is not None and (img.shape[0] == 0 or img.shape[1] == 0):
            return str(filepath), "[CV2] 图片尺寸无效"
    else:
        # 其他格式用普通cv2检查
        try:
            img = cv2.imread(filepath)
            if img is None:
                return str(filepath), "[CV2] cv2.imread返回None"
            if img.shape[0] == 0 or img.shape[1] == 0:
                return str(filepath), "[CV2] 图片尺寸无效"
        except Exception as e:
            return str(filepath), f"[CV2] {e}"

    return None, None


def find_corrupt_images(dataset_path, extensions=None, max_workers=8):
    """并行扫描数据集目录，找出损坏的图片文件"""
    if extensions is None:
        extensions = ['.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG', '.bmp', '.BMP']

    corrupt_files = []
    dataset_path = Path(dataset_path)

    # 收集所有图片文件
    all_files = []
    for ext in extensions:
        for img_path in dataset_path.rglob(f'*{ext}'):
            all_files.append(img_path)

    total_files = len(all_files)
    print(f"发现 {total_files} 个图片文件，开始并行检测...")

    # 并行处理
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(check_single_file, f): f for f in all_files}
        completed = 0
        for future in as_completed(futures):
            completed += 1
            if completed % 500 == 0:
                print(f"进度: {completed}/{total_files} ({completed*100//total_files}%)")
            filepath, error = future.result()
            if filepath and error:
                corrupt_files.append((filepath, error))
                print(f"[损坏] {filepath}")
                print(f"  错误: {error}")

    return corrupt_files, total_files


def main():
    if len(sys.argv) < 2:
        print("使用方法: python find_corrupt_images.py <数据集路径>")
        print("示例: python find_corrupt_images.py ./datasets/yolo_data")
        sys.exit(1)

    dataset_path = sys.argv[1]

    if not os.path.exists(dataset_path):
        print(f"错误: 路径不存在 - {dataset_path}")
        sys.exit(1)

    print(f"开始扫描数据集: {dataset_path}")
    print("-" * 50)

    corrupt_files, total_files = find_corrupt_images(dataset_path)

    print("-" * 50)
    print(f"扫描完成!")
    print(f"总文件数: {total_files}")
    print(f"损坏文件数: {len(corrupt_files)}")

    if corrupt_files:
        print("\n损坏文件列表:")
        for filepath, error in corrupt_files:
            print(f"  {filepath}")
            print(f"    原因: {error}")

        output_file = "corrupt_images_list.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            for filepath, error in corrupt_files:
                f.write(f"{filepath}\n")
                f.write(f"  错误: {error}\n")
        print(f"\n损坏文件列表已保存到: {output_file}")
    else:
        print("\n没有发现损坏的图片文件!")


if __name__ == "__main__":
    main()