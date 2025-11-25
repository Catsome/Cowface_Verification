import csv
import os

def compare_csv_files(file1, file2):
    """
    比较两个CSV文件的差异

    Args:
        file1 (str): 第一个CSV文件路径
        file2 (str): 第二个CSV文件路径

    Returns:
        dict: 包含差异统计结果的字典
    """

    # 读取第一个CSV文件
    data1 = {}
    try:
        with open(file1, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    key = row[0].strip()
                    value = row[1].strip()
                    data1[key] = value
    except Exception as e:
        print(f"读取文件 {file1} 时出错: {e}")
        return None

    # 读取第二个CSV文件
    data2 = {}
    try:
        with open(file2, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 2:
                    key = row[0].strip()
                    value = row[1].strip()
                    data2[key] = value
    except Exception as e:
        print(f"读取文件 {file2} 时出错: {e}")
        return None

    # 检查两个文件是否包含相同的键
    keys1 = set(data1.keys())
    keys2 = set(data2.keys())

    if keys1 != keys2:
        print("警告: 两个文件包含不同的编号_编号对")
        print(f"文件1独有的键: {keys1 - keys2}")
        print(f"文件2独有的键: {keys2 - keys1}")
        print("将只比较共有的键")
        common_keys = keys1 & keys2
    else:
        common_keys = keys1

    # 找出差异项
    differences = []
    diff_count_total = 0
    diff_count_le10 = 0
    diff_count_gt10 = 0

    differences_le10 = []  # 差值<=10的差异项
    differences_gt10 = []  # 差值>10的差异项

    for key in common_keys:
        if data1[key] != data2[key]:
            diff_count_total += 1

            # 解析编号
            try:
                num1, num2 = map(int, key.split('_'))
                num_diff = abs(num1 - num2)

                diff_item = {
                    'key': key,
                    'value1': data1[key],
                    'value2': data2[key],
                    'num_diff': num_diff
                }

                if num_diff <= 10:
                    diff_count_le10 += 1
                    differences_le10.append(diff_item)
                else:
                    diff_count_gt10 += 1
                    differences_gt10.append(diff_item)

                differences.append(diff_item)

            except ValueError:
                print(f"警告: 无法解析键 '{key}'，跳过此项")
                continue

    # 构建结果
    result = {
        'total_differences': diff_count_total,
        'differences_le10': {
            'count': diff_count_le10,
            'items': differences_le10
        },
        'differences_gt10': {
            'count': diff_count_gt10,
            'items': differences_gt10
        },
        'all_differences': differences
    }

    return result

def print_statistics(result):
    """打印统计结果"""
    print("=" * 60)
    print("CSV文件差异统计结果")
    print("=" * 60)

    print(f"\n总体统计:")
    print(f"总差异项数量: {result['total_differences']}")
    print(f"编号差值 ≤ 10 的差异项数量: {result['differences_le10']['count']}")
    print(f"编号差值 > 10 的差异项数量: {result['differences_gt10']['count']}")

    # 打印差值≤10的差异项详情
    if result['differences_le10']['count'] > 0:
        print(f"\n编号差值 ≤ 10 的差异项详情:")
        print("-" * 40)
        for item in result['differences_le10']['items']:
            print(f"编号: {item['key']}")
            print(f"  文件1判断值: {item['value1']}")
            print(f"  文件2判断值: {item['value2']}")
            print(f"  编号差值: {item['num_diff']}")
            print()

    # 打印差值>10的差异项详情
    if result['differences_gt10']['count'] > 0:
        print(f"\n编号差值 > 10 的差异项详情:")
        print("-" * 40)
        for item in result['differences_gt10']['items']:
            print(f"编号: {item['key']}")
            print(f"  文件1判断值: {item['value1']}")
            print(f"  文件2判断值: {item['value2']}")
            print(f"  编号差值: {item['num_diff']}")
            print()

def save_detailed_report(result, output_file):
    """保存详细报告到CSV文件"""
    try:
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # 写入表头
            writer.writerow(['编号_编号', '文件1判断值', '文件2判断值', '编号差值', '差值分组'])

            # 写入所有差异项
            for item in result['all_differences']:
                group = '差值≤10' if item['num_diff'] <= 10 else '差值>10'
                writer.writerow([item['key'], item['value1'], item['value2'], item['num_diff'], group])

        print(f"详细报告已保存到: {output_file}")
    except Exception as e:
        print(f"保存详细报告时出错: {e}")

def main():
    # 文件路径配置
    file1 = "submission (1).csv"  # 请修改为第一个CSV文件路径
    file2 = "submission.csv"  # 请修改为第二个CSV文件路径
    output_file = "../differences_report.csv"  # 输出报告文件路径

    # 检查文件是否存在
    if not os.path.exists(file1):
        print(f"错误: 文件 {file1} 不存在")
        return
    if not os.path.exists(file2):
        print(f"错误: 文件 {file2} 不存在")
        return

    # 比较文件
    print("正在比较CSV文件...")
    result = compare_csv_files(file1, file2)

    if result is None:
        print("文件比较失败")
        return

    # 打印统计结果
    print_statistics(result)

    # 保存详细报告
    if result['total_differences'] > 0:
        save_detailed_report(result, output_file)

    print("比较完成!")

if __name__ == "__main__":
    main()