from re import X
from point import Point
from RotationMatrix import element_to_matrix
import numpy as np
import random




# 内方位元素一直是常量
f=0.035 #焦距单位是m
x0,y0=0.0,0.0 
# 矩阵实在是太大了，必须给设置一下输出格式，要不然numpy多管闲事自动换行
np.set_printoptions(
    linewidth=np.inf,  # 禁止自动换行的关键参数
    threshold=np.inf   # 显示全部元素（避免大矩阵显示...）
)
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
# 需要的数据有4个平高控制点，剩下所有点的像点坐标
know_points=real_points[:4]
unknown_points=real_points[4:] # 最后3个点作为加密点

# ==============数据读取之后进入计算==============
# 1. 定义初始值
# 使用绝对定向得到的点坐标作为初始值，覆盖掉真实值
unknown_points[0].X=560091.668
unknown_points[0].Y=2310122.560
unknown_points[0].Z=12.619
unknown_points[1].X=560102.203
unknown_points[1].Y=2310129.685
unknown_points[1].Z=19.519
unknown_points[2].X=560060.659
unknown_points[2].Y=2310193.157
unknown_points[2].Z=15.490
# 外方位元素也是待求量
(phi1,omega1,kappa1,phi2,omega2,kappa2) = (
    0.0,0.0,0.0,0.0,0.0,0.0)
X_S1 = real_X_S1 + random.uniform(-1, 1)      # 位置扰动±1米
Y_S1 = real_Y_S1 + random.uniform(-1, 1)
Z_S1 = real_Z_S1 + random.uniform(-1, 1)
X_S2 = real_X_S2 + random.uniform(-1, 1)
Y_S2 = real_Y_S2 + random.uniform(-1, 1)
Z_S2 = real_Z_S2 + random.uniform(-1, 1)


# 完整矩阵的每一块
# A1和A2的行数是2*点数，列数是6
A1=np.zeros((2*(len(know_points)+len(unknown_points)),6))
A2=np.zeros((2*(len(know_points)+len(unknown_points)),6))
# B1和B2的行数是2*点数，列数是3*未知点数
B1=np.zeros((2*(len(know_points)+len(unknown_points)),3*len(unknown_points)))
B2=np.zeros((2*(len(know_points)+len(unknown_points)),3*len(unknown_points)))
# 常数项的行数是2*点数，列数是1
l1=np.zeros((2*(len(know_points)+len(unknown_points)),1))
l2=np.zeros((2*(len(know_points)+len(unknown_points)),1))


# 2. 进入迭代循环，设置最大迭代次数我100次
for iteration in range(100):
    # 3. 首先计算左右片的旋转矩阵
    R_left = element_to_matrix(phi1, omega1, kappa1)
    R_right = element_to_matrix(phi2, omega2, kappa2)
    # 4. 然后遍历每个已知点，给每个点计算对应的系数和改正数，B1B2矩阵全是0
    # 遍历所有点（控制点+加密点）
    for i, point in enumerate(know_points+unknown_points):
        # 获取当前点的地面坐标，未知点那就是近似坐标
        Xj, Yj, Zj = point.X, point.Y, point.Z

        # if i < len(know_points):  # 控制点
        # else:  # 加密点
        
        # ------------------------- 左像片 -------------------------
        # 计算坐标差，是当前点和左摄影中心的坐标差
        dX1 = Xj - X_S1
        dY1 = Yj - Y_S1
        dZ1 = Zj - Z_S1
        
        # 转换到左像空间坐标系

        # TODO: 以后这里共线方程这里都要记得转置！！！！
        # x = -f * [a₁₁·ΔX + a₂₁·ΔY + a₃₁·ΔZ] / [a₁₃·ΔX + a₂₃·ΔY + a₃₃·ΔZ]
        # y = -f * [a₁₂·ΔX + a₂₂·ΔY + a₃₂·ΔZ] / [a₁₃·ΔX + a₂₃·ΔY + a₃₃·ΔZ]
        # 这里其实是X_共线方程，双拼输入法gsxmfhig
        X_gsxmfhig, Y_gsxmfhig, Z_gsxmfhig = R_left.T @ np.array([dX1, dY1, dZ1])

        # 利用共线方程，得到像点坐标的近似值（后面与观测值相减形成残差值）
        # 这里命名为x_calc_left是因为“计算值”，就是近似值，为了与appro区分
        x_calc_left = -f * X_gsxmfhig / Z_gsxmfhig if Z_gsxmfhig != 0 else 0
        y_calc_left = -f * Y_gsxmfhig / Z_gsxmfhig if Z_gsxmfhig != 0 else 0
        
        # 观测值
        x_obs_left = point.left_x
        y_obs_left = point.left_y
        
        # 计算常数项（观测值 - 近似值）
        l1[2*i, 0] = x_obs_left - x_calc_left
        l1[2*i+1, 0] = y_obs_left - y_calc_left
        
        # 计算左像片的偏导数（解析公式）
        # 对线元素（Xs1, Ys1, Zs1）的偏导数
        # 左片像点，填充A1矩阵
        
        H_left = Z_S1 - Zj  #TODO: 我不知道这里是不是得用H，或者直接用Z_S1
        A1[2*i, 0] = -f/H_left # 不知道这里是不是用Z的航高，还是需要减去地面高程
        A1[2*i, 1] = 0
        A1[2*i, 2] = -x_obs_left/H_left
        A1[2*i,3] = -f*(1+(x_obs_left**2/f**2))
        A1[2*i,4] = -x_calc_left*y_calc_left/f
        A1[2*i,5] = y_calc_left

        # 一个方程的第二行是y的系数
        A1[2*i+1, 0] = 0
        A1[2*i+1, 1] = -f/H_left
        A1[2*i+1, 2] = -y_obs_left/H_left
        A1[2*i+1, 3] = -x_calc_left*y_calc_left/f
        A1[2*i+1, 4]=-f*(1+(x_obs_left**2/f**2))
        A1[2*i+1, 5]=-x_calc_left

        

        # 如果是加密点，需要额外继续填充B1B2。
        # 因为控制点不用填充，所以这里判断加密点。
        if i >= len(know_points):  # 加密点
            # 其实系数和前面A矩阵是重复的
            B1[2*i, (i-len(know_points))*3] = - A1[2*i, 0]
            B1[2*i, (i-len(know_points))*3+1] = - A1[2*i, 1]
            B1[2*i, (i-len(know_points))*3+2] = - A1[2*i, 2]
            
            # y坐标对地面点坐标的偏导
            B1[2*i+1, (i-len(know_points))*3] = - A1[2*i+1, 0]
            B1[2*i+1, (i-len(know_points))*3+1] = - A1[2*i+1, 1]
            B1[2*i+1, (i-len(know_points))*3+2] = - A1[2*i+1, 2]
    
    
        # ------------------------- 右像片 -------------------------
        dX2 = Xj - X_S2
        dY2 = Yj - Y_S2
        dZ2 = Zj - Z_S2
        X_gsxmfhig, Y_gsxmfhig, Z_gsxmfhig = R_right.T @ np.array([dX2, dY2, dZ2])
        x_calc_right = -f * X_gsxmfhig / Z_gsxmfhig if Z_gsxmfhig != 0 else 0
        y_calc_right = -f * Y_gsxmfhig / Z_gsxmfhig if Z_gsxmfhig != 0 else 0
        # 观测值
        x_obs_right = point.right_x
        y_obs_right = point.right_y
        
        # 计算常数项（观测值 - 近似值）
        l2[2*i, 0] = x_obs_right - x_calc_right
        l2[2*i+1, 0] = y_obs_right - y_calc_right
        # 填充A2矩阵
        H_right = Z_S2 - Zj  #TODO: 这里也是
        A2[2*i, 0] = -f/H_right # 不知道这里是不是用Z的航高，还是需要减去地面高程
        A2[2*i, 1] = 0
        A2[2*i, 2] = -x_obs_right/H_right
        A2[2*i,3] = -f*(1+(x_obs_right**2/f**2))
        A2[2*i,4] = -x_calc_right*y_calc_right/f
        A2[2*i,5] = y_calc_right
        A2[2*i+1, 0] = 0
        A2[2*i+1, 1] = -f/Z_S2
        A2[2*i+1, 2] = -y_obs_right/Z_S2
        A2[2*i+1, 3] = -x_calc_right*y_calc_right/f
        A2[2*i+1, 4]=-f*(1+(x_obs_right**2/f**2))
        A2[2*i+1, 5]=-x_calc_right
        if i >= len(know_points):  # 加密点
            # 其实系数和前面A矩阵是重复的
            B2[2*i, (i-len(know_points))*3] = - A2[2*i, 0]
            B2[2*i, (i-len(know_points))*3+1] = - A2[2*i, 1]
            B2[2*i, (i-len(know_points))*3+2] = - A2[2*i, 2]
            
            # y坐标对地面点坐标的偏导
            B2[2*i+1, (i-len(know_points))*3] = - A2[2*i+1, 0]
            B2[2*i+1, (i-len(know_points))*3+1] = - A2[2*i+1, 1]
            B2[2*i+1, (i-len(know_points))*3+2] = - A2[2*i+1, 2]
    # for循环后，矩阵已经构造好了，可以开始列立法方程求解了
    # A是A1、A2拼接起来的大矩阵，A1A2在对角线，副对角线全是0
    A = np.block([[A1, np.zeros((A1.shape[0], A2.shape[1]))],
              [np.zeros((A2.shape[0], A1.shape[1])), A2]])
    print("矩阵A：")
    print(A)
    # B1在上B2在下
    B = np.vstack((B1, B2))
    print("矩阵B：")
    print(B)
    # L也需要拼接
    L = np.vstack((l1, l2))
    print("矩阵L：")
    print(L)
    N11=A.T @ A
    N12=A.T @ B
    N21=B.T @ A
    N22=B.T @ B
    u1=A.T @ L
    u2=B.T @ L
    # 解方程
    t=np.linalg.inv(N11-N12@np.linalg.inv(N22)@N12.T
        )@(u1-N12@np.linalg.inv(N22)@u2)
    X=np.linalg.inv(N22-N12.T@np.linalg.inv(N11)@N12
        )@(u2-N12.T @ np.linalg.inv(N11)@u1)
    print("矩阵t：")
    print(t)
    print("矩阵X：")
    print(X)

    # 更新参数，一定要确保是纯数值，否则会则第二轮循环报错
    X_S1 += t[0].item()  # 或 t[0][0]，转为float
    Y_S1 += t[1].item()
    Z_S1 += t[2].item()
    phi1 += t[3].item()
    omega1 += t[4].item()
    kappa1 += t[5].item()
    X_S2 += t[6].item()
    Y_S2 += t[7].item()
    Z_S2 += t[8].item()
    phi2 += t[9].item()
    omega2 += t[10].item()
    kappa2 += t[11].item()
    # 更新加密点地面坐标
    for j, point in enumerate(unknown_points):
        point.X += X[3*j].item()
        point.Y += X[3*j + 1].item()
        point.Z += X[3*j + 2].item()
    
    
    # 如果t和X每一个改正数元素都小于1e-6，则停止循环
    if np.all(np.abs(t) < 1e-6) and np.all(np.abs(X) < 1e-6):
        print("计算完成，已收敛，迭代次数:", iteration+1)
        break
# 打印结果
print("迭代次数:", iteration+1)
print("改正数t:", t)
print("改正数X:", X)

print("外方位元素：")
print(f"phi1={phi1:.4f}, omega1={omega1:.4f}, kappa1={kappa1:.4f}")
print(f"phi2={phi2:.4f}, omega2={omega2:.4f}, kappa2={kappa2:.4f}")

print("更新后的未知点坐标：")
for i,point in enumerate(unknown_points):
    # print(f"点{i+1:2d}: X={point.X:.4f}, Y={point.Y:.4f}, Z={point.Z:.4f}")
    print(f"点{i+1:2d}: X={point.X:.4f}, Y={point.Y:.4f}, Z={point.Z:.4f}")
