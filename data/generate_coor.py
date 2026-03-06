import random
import math

def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def generate_points(n=7, min_dist=10.0, low=0.0, high=100.0):
    points = []
    attempts = 0
    max_attempts = 10000  # 防止无限循环

    while len(points) < n and attempts < max_attempts:
        # 生成一个随机点，保留1位小数
        x = round(random.uniform(low, high), 1)
        y = round(random.uniform(low, high), 1)
        new_point = (x, y)

        # 检查是否与已有所有点距离 >= min_dist
        valid = True
        for p in points:
            if distance(new_point, p) < min_dist:
                valid = False
                break

        if valid:
            points.append(new_point)
        attempts += 1

    if len(points) < n:
        raise RuntimeError(f"无法在 {max_attempts} 次尝试内生成 {n} 个满足最小距离的点，请调整参数。")

    return points

if __name__ == "__main__":
    random.seed(22)  # 可选：固定随机种子以便复现结果
    try:
        pts = generate_points()
        print("生成的7个点（X, Y），单位：米，保留1位小数：")
        for i, (x, y) in enumerate(pts, 1):
            print(f"点{i}: ({x}, {y})")
    except RuntimeError as e:
        print(e)