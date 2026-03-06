from point import Point
from RotationMatrix import element_to_matrix
import numpy as np

# ==============数据读取模块============== 
# 3个内方位元素
f = 303.764  
x0, y0 = 0.0, 0.0
M=2250 # 比例尺，为什么需要这个？

# 像控点坐标
known_points=[]
# 对应B653
known_points.append(Point(510733.740, 3788809.687, 35.699, 0.0,0.0,0.0,0.0))
# 对应B655
known_points.append(Point(510956.450, 3788744.675, 42.543, 0.0, 0.0, 0.0, 0.0))
# 对应B654
known_points.append(Point(510741.960, 3788603.388, 39.657, 0.0, 0.0, 0.0, 0.0))
# 对应B696
known_points.append(Point(510923.200, 3788330.067, 68.383, 0.0, 0.0, 0.0, 0.0))



# 模型点坐标
model_points=[]
model_points.append(Point(-2.463, -70.626, -302.147, 0.0, 0.0, 0.0, 0.0))
model_points.append(Point(9.556, 88.416, -309.057, 0.0, 0.0, 0.0, 0.0))
model_points.append(Point(92.681, -95.083, -293.196, 0.0, 0.0, 0.0, 0.0))
model_points.append(Point(20.976, 22.900, -306.748, 0.0, 0.0, 0.0, 0.0))
model_points.append(Point(86.947, 74.053, -307.356, 0.0, 0.0, 0.0, 0.0))
model_points.append(Point(101.447, 21.744, -303.05, 0.0, 0.0, 0.0, 0.0))
# 下面是控制点的模型点坐标，B653：
model_points.append(Point(9.576, 88.408, -309.037, 0.0, 0.0, 0.0, 0.0))
model_points.append(Point(92.552, 61.935, -305.170, 0.0, 0.0, 0.0, 0.0))
model_points.append(Point(10.764, 10.794, -306.671, 0.0, 0.0, 0.0, 0.0))
model_points.append(Point(76.071, -93.153, -293.572, 0.0, 0.0, 0.0, 0.0))


# 相对定向五元素
phi2 = 0.00179
omega2 = 0.00676
kappa2 = 0.00106
bu=89.19
bv=-2.950
bw=0.786
mu=-0.0332
gamma=0.00885

# ==============数据读取之后进入计算==============

# 1. 计算重心，模型重心和地面重心
# 提取控制点的模型点坐标和地面点坐标，也就是最后len(known_points)个点
model_coords = np.array([[p.X, p.Y, p.Z] for p in model_points[-len(known_points):]]) # 控制点的模型点坐标
all_model_coords = np.array([[p.X, p.Y, p.Z] for p in model_points])
known_coords = np.array([[p.X, p.Y, p.Z] for p in known_points]) # 控制点的地摄坐标

# 辅助坐标重心，模型重心
model_center = (np.mean(model_coords, axis=0))*M/1000 # 为什么这里是用乘过比例尺的？
# 物方坐标重心
ground_center = np.mean(known_coords, axis=0)

# 2. 坐标重心化，这一步看起来简单，其实里面很多坑。
# 控制点的重心化地摄坐标
known_centered_ground_coords = np.zeros_like(known_coords)
for i in range(len(known_coords)):
    known_centered_ground_coords[i] = known_coords[i] - ground_center
# 重心化辅助坐标
centered_model_coords = np.zeros_like(all_model_coords)
for i in range(len(all_model_coords)):
    centered_model_coords[i] = all_model_coords[i]*M/1000 - model_center
# 提取控制点的重心化辅助坐标
known_centered_model_coords=centered_model_coords[-len(known_points):]
# 提取待定点的重心化辅助坐标
unknown_centered_model_coords=centered_model_coords[:-len(known_points)]


# 需要迭代求解的值有7个参数
# X_S,Y_S,Z_S=model_center
X_S,Y_S,Z_S=0,0,0 # 因为已经重心化了，平移参数先设置为0
phi,omega,kappa=0,0,0 # 3个旋转参数
lambda_val=1 # lambda本身是python的一个关键字，所以用加个val
R0=np.eye(3) # 3*3矩阵，初始是单位阵
# 最后需要求解各未知点的地摄坐标
unknown_centered_ground_coords = np.zeros_like(unknown_centered_model_coords)



for iteration in range(100): # 设置100为最大迭代次数
    # 3. 给每一个控制点建立其系数矩阵，3行7列，并拼接成大矩阵
    A=np.zeros((len(known_points)*3,7))
    # 矩阵内容的填充使用的是控制点的重心化辅助坐标
    for i in range(len(known_points)):
        A[i*3+0,0]=1
        A[i*3+1,1]=1
        A[i*3+2,2]=1
        A[i*3+0,3]=known_centered_model_coords[i,0]
        A[i*3+0,4]=-known_centered_model_coords[i,2]
        A[i*3+0,6]=-known_centered_model_coords[i,1]
        A[i*3+1,3]=known_centered_model_coords[i,1]
        A[i*3+1,5]=-known_centered_model_coords[i,2]
        A[i*3+1,6]=known_centered_model_coords[i,0]
        A[i*3+2,3]=known_centered_model_coords[i,2]
        A[i*3+2,4]=known_centered_model_coords[i,0]
        A[i*3+2,5]=known_centered_model_coords[i,1]


    # 4. 构建残差值向量，似乎常数项的计算比较复杂。重心化坐标-使用参数求解得到的坐标-又减去一个什么？
    R0=element_to_matrix(phi,omega,kappa) # 使用当前的角元素，计算旋转矩阵


    # 残差向量和系数矩阵的行数相同
    L=np.zeros(len(known_points)*3)
    for i in range(len(known_points)):
        # 残差值的计算公式没找到，于是自己猜的，不知道对不对
        # 每个点填充3行，观测值-近似值，也就是
        approx=lambda_val*(R0@known_centered_model_coords[i])+np.array([X_S,Y_S,Z_S])
        L[i*3+0]=known_centered_ground_coords[i,0]-approx[0]
        L[i*3+1]=known_centered_ground_coords[i,1]-approx[1]
        L[i*3+2]=known_centered_ground_coords[i,2]-approx[2]

    # 列立法方程求解
    X=np.linalg.inv((A.T@A))@A.T@L
    # 对参数进行改正
    X_S+=X[0]
    Y_S+=X[1]
    Z_S+=X[2]
    lambda_val=lambda_val*(1+X[3])
    phi+=X[4]
    omega+=X[5]
    kappa+=X[6]


    # 检查是否改正数都已经小于1e-6
    if np.all(np.abs(X) < 1e-6):
        print("已收敛，迭代次数：",iteration+1)
        break
# 迭代完成，打印结果
print("平移参数：X_S={:.4f},Y_S={:.4f},Z_S={:.4f}".format(X_S,Y_S,Z_S))
print("旋转参数：φ={:.8f},ω={:.8f},κ={:.8f}".format(phi,omega,kappa))
print("缩放参数：λ={:.4f}".format(lambda_val))


# 已经得到了7参数转换矩阵，开始转换剩余的未知点
for i in range(len(unknown_centered_model_coords)):
    unknown_centered_ground_coords[i]=lambda_val*(R0@unknown_centered_model_coords[i])+np.array([X_S,Y_S,Z_S])
# 统一加回到重心上
for i in range(len(unknown_centered_ground_coords)):
    unknown_centered_ground_coords[i]+=ground_center



# 打印未知点的地摄坐标
print("未知点的地摄坐标：")
for i in range(len(unknown_centered_ground_coords)):
    print(f"点{i+1}: {unknown_centered_ground_coords[i]}")
