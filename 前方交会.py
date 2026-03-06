from point import Point
from RotationMatrix import element_to_matrix
import numpy as np
'''
留点笔记：
    # numpy的一个很神奇的特性，会自动把一位数组视为列向量
    vec1 = real_R_left.T @ np.array([dX1, dY1, dZ1]) 
    # 这里其实就是列向量相乘的 [u,v,w]^T=R*[x,y,-f]^T
    r_cam_left = np.array([point.left_x, point.left_y, -f])
    r_aux_left = R_left @ r_cam_left
    


'''

# 内方位元素一直是常量
f=0.035 #焦距单位是m
x0,y0=0.0,0.0 

# ==================第一部分：生成数据==================
# 给真实的坐标值赋值，这里使用批量赋值的写法
(real_X_S1,real_Y_S1,real_Z_S1,real_phi1,real_omega1,real_kappa1,
real_X_S2,real_Y_S2,real_Z_S2,real_phi2,real_omega2,real_kappa2) = (
    560030.5,2310145.1,160.1,0.106,0.114,0.201,
    560070.2,2310145.9,161.2,0.200,0.132,0.162)
real_points=[]
real_points.append(Point(560095.8,2310114.0,11.0,0.0,0.0,0.0,0.0))
real_points.append(Point(560012.4,2310191.9,15.9,0.0,0.0,0.0,0.0))
real_points.append(Point(560018.4,2310112.1,6.0,0.0,0.0,0.0,0.0))
real_points.append(Point(560065.1,2310134.6,18.9,0.0,0.0,0.0,0.0))
real_points.append(Point(560089.0,2310123.2,7.9,0.0,0.0,0.0,0.0))
real_points.append(Point(560095.9,2310131.9,19.2,0.0,0.0,0.0,0.0))
real_points.append(Point(560060.1,2310193.2,6.4,0.0,0.0,0.0,0.0))


# 下面通过共线方程开始计算每个地面点对应的像点坐标。
real_R_left=element_to_matrix(real_phi1,real_omega1,real_kappa1)
real_R_right=element_to_matrix(real_phi2,real_omega2,real_kappa2)
for point in real_points:
    # -----------------------地面点在左片中的像点坐标-----------------------
    # 地面点到左摄站的向量
    dX1 = point.X - real_X_S1
    dY1 = point.Y - real_Y_S1
    dZ1 = point.Z - real_Z_S1

    # TODO: 我不明白这里为什么是用转置
    # 用转置！计算共线方程系数！！
    # numpy的一个很神奇的特性⭐⭐⭐，会自动把一位数组视为列向量
    vec1 = real_R_left.T @ np.array([dX1, dY1, dZ1]) 
    X_img1, Y_img1, Z_img1 = vec1

    # 共线方程
    point.left_x = -f * X_img1 / Z_img1
    point.left_y = -f * Y_img1 / Z_img1

    # -----------------------地面点在右片中的像点坐标-----------------------
    dX2 = point.X - real_X_S2
    dY2 = point.Y - real_Y_S2
    dZ2 = point.Z - real_Z_S2

    vec2 = real_R_right.T @ np.array([dX2, dY2, dZ2])  # 修改这里
    X_img2, Y_img2, Z_img2 = vec2



    point.right_x = -f * X_img2 / Z_img2
    point.right_y = -f * Y_img2 / Z_img2



# ==================第二部分：执行计算==================
# ==============数据读取模块==============
# 到这里，需要的数据都已经准备好了。现在需要整理一下，哪些是需要用于计算的。
# 就像是刚刚从数据文件读进来一样
# 给每个外方位元素赋值
(X_S1,Y_S1,Z_S1,phi1,omega1,kappa1,
X_S2,Y_S2,Z_S2,phi2,omega2,kappa2)=(
    real_X_S1,real_Y_S1,real_Z_S1,real_phi1,real_omega1,real_kappa1,
    real_X_S2,real_Y_S2,real_Z_S2,real_phi2,real_omega2,real_kappa2)
# 给每个点的像点坐标赋值
points=[]
for point in real_points:
    points.append(Point(0,0,0,point.left_x,point.left_y,point.right_x,point.right_y))


# ==============数据读取之后进入计算==============
# 1. 使用角元素计算两个像片各自的旋转矩阵
R_left=element_to_matrix(phi1,omega1,kappa1)
R_right=element_to_matrix(phi2,omega2,kappa2)

# 2. 计算基线分量
B_u=X_S2-X_S1
B_v=Y_S2-Y_S1
B_w=Z_S2-Z_S1

# 3. 计算每个点的像空辅坐标
for point in points:
    # 左片：R1 是单位阵（基准）
    r_cam_left = np.array([point.left_x, point.left_y, -f])
    r_aux_left = R_left @ r_cam_left  # 关键修正：用转置
    point.u1, point.v1, point.w1 = r_aux_left

    # 右片：用 R2 转到像空辅
    r_cam_right = np.array([point.right_x, point.right_y, -f])
    r_aux_right = R_right @ r_cam_right 
    point.u2, point.v2, point.w2 = r_aux_right

# 4. 计算每个点对应的比例系数N1,N2
N1s=[]
N2s=[]
for point in points:
    denom = point.u1 * point.w2 - point.u2 * point.w1
    if abs(denom) < 1e-12:
        # 避免除零（实际数据一般不会）
        denom = 1e-12
    N1 = (B_u * point.w2 - B_w * point.u2) / denom
    N2 = (B_u * point.w1 - B_w * point.u1) / denom
    N1s.append(N1)
    N2s.append(N2)

# 5. 开始计算每个点对应的地面坐标
for i in range(len(points)):
    point=points[i]
    N1=N1s[i]
    N2=N2s[i]
    point.X=X_S1+N1*point.u1
    point.Y=(Y_S1+N1*point.v1+Y_S2+N2*point.v2)/2
    point.Z=Z_S1+N1*point.w1






# ==================第三部分：结果检验==================
# 前方交会是为了计算得到地面点坐标，所以这里需要检验计算得到的地面点坐标和真实地面点坐标是否一致。
# 输出真实地面点坐标和计算得到的地面点坐标


error_threshold = 0.1
errors_exceed = []

# 检查每个点的 X, Y, Z 分量误差
for i in range(len(real_points)):
    real_point = real_points[i]
    point = points[i]
    
    dx = abs(real_point.X - point.X)
    dy = abs(real_point.Y - point.Y)
    dz = abs(real_point.Z - point.Z)
    
    if dx > error_threshold or dy > error_threshold or dz > error_threshold:
        errors_exceed.append((i, real_point, point, dx, dy, dz))

# 输出检查结果
if not errors_exceed:
    print("✅ 所有计算结果正确（X、Y、Z 各分量误差均 ≤ 0.1 米）")
else:
    print(f"❌ 发现 {len(errors_exceed)} 个点存在坐标分量误差超过 {error_threshold} 米：\n")
    for i, real_point, point, dx, dy, dz in errors_exceed:
        print(f"点 {i+1}:")
        print(f"  真实坐标: ({real_point.X:.3f}, {real_point.Y:.3f}, {real_point.Z:.3f})")
        print(f"  计算坐标: ({point.X:.3f}, {point.Y:.3f}, {point.Z:.3f})")
        print(f"  误差 (ΔX, ΔY, ΔZ): ({dx:.6f}, {dy:.6f}, {dz:.6f}) 米\n")

# 对齐输出全部结果
print("真实地面点坐标            计算得到的地面点坐标")
print("-" * 60)
for i in range(len(real_points)):
    real_point = real_points[i]
    point = points[i]
    print(
        f"({real_point.X:9.3f}, {real_point.Y:9.3f}, {real_point.Z:7.3f})   "
        f"({point.X:9.3f}, {point.Y:9.3f}, {point.Z:7.3f})"
    )
