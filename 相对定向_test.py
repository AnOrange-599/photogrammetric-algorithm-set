# 这里使用的是连续法相对定向，相对定向5元素是：phi2,omega2,kappa2,mu(bv/bu),gamma(bw/bu)
from point import Point
from RotationMatrix import element_to_matrix
import numpy as np


# ==============数据读取模块==============
f=303.764 # 这里还是直接使用毫米吧
x0,y0=0.0,0.0 

points=[]
points.append(Point(0,0,0,-2.476916,-71.001505,-92.907230,-69.077951))
points.append(Point(0,0,0,9.392405,86.902544,-77.102675,88.203241))
points.append(Point(0,0,0,96.021686,-98.511098,2.519759,-97.488590))
points.append(Point(0,0,0,20.772895,22.672470,-67.192971,24.194982))
points.append(Point(0,0,0,85.930972,73.183847,-1.507368,73.753739))
points.append(Point(0,0,0,101.686771,21.801327,12.410230,22.484399))
'''
# 点B653
points.append(Point(0,0,0,9.413402,86.902533,-77.087517,88.199725))
# 点B655
points.append(Point(0,0,0,92.125849,61.650859,3.914296,62.236197))
# # 点B654，这个点似乎存在异常，不要使用！
# points.append(Point(0,0,0,10.661966,17.866419,-77.449563,12.349218))
# 点B696
points.append(Point(0,0,0,78.713008,-96.388266,-14.639085,-95.192590))
'''


# ==============数据读取之后进入计算==============
# 1. 给相对定向元素设置初始值
phi2,omega2,kappa2,mu,gamma=(0.0,0.0,0.0,0.0,0.0)
# bu = 1 # 可能是1，可能是x1-x2，按照PPT示例的具体数值是89.19
bu=89.19
delta_phi2,delta_omega2,delta_kappa2,delta_mu,delta_gamma=(1.0,1.0,1.0,1.0,1.0) # 改正数先取很大的值，方便进入迭代
# 设置初始旋转矩阵，就是一个三阶单位阵
R2 = np.eye(3)
# 2. 进入迭代循环求解，所有参数的改正数变化量小于1e-6的时候停止迭代。只要有1个大于就继续迭代。
# 关键：判断改正数的绝对值是否大于阈值
max_iterations = 100
iteration = 0
while(abs(delta_phi2)>1e-6 or abs(delta_omega2)>1e-6 or abs(delta_kappa2)>1e-6 or abs(delta_mu)>1e-6 or abs(delta_gamma)>1e-6):    

    iteration += 1
    R2=element_to_matrix(phi2,omega2,kappa2)
    # 计算bv,bw，就是根据mu,gamma,bu计算的
    bv=mu*bu
    bw=gamma*bu
    
    # 4. 计算右片像点的像空辅坐标
    for point in points:
        # 对右片
        r_cam_right = np.array([point.right_x, point.right_y, -f]) # 也就是[x2,y2,-f]
        r_ground_right = R2 @ r_cam_right  # (u2, v2, w2)
        point.u2, point.v2, point.w2 = r_ground_right[0], r_ground_right[1], r_ground_right[2]
    # 还有一点，左片的像空辅坐标就是它的像点坐标
    for point in points:
        point.u1, point.v1, point.w1 = point.left_x, point.left_y, -f
    # 第一轮循环，各个像空辅其实就是像空间坐标
    # 5. 计算系数矩阵和残差
    # 得到的系数矩阵A应该是一个n*5的矩阵，n是同名像点个数，也就是len(points)
    A = np.zeros((len(points), 5))
    L = np.zeros(len(points))
    for i in range(len(points)):
        # 应该先计算N1,N2
        point=points[i]
        denom = point.u1 * point.w2 - point.u2 * point.w1
        if abs(denom) < 1e-12:
            # 避免除零（实际数据一般不会）
            denom = 1e-12
        # 因为这里没有使用bw，所以用gamma*bu来表示
        N1 = (bu * point.w2 - bw * point.u2) / denom
        N2 = (bu * point.w1 - bw * point.u1) / denom
        
        # 系数的填充
        # a = - (u2*v2)/w2 * N2
        a = -(point.u2 * point.v2) * N2 / point.w2
        # b = - (w2 + v2²/w2) * N2
        b = - (point.w2 + (point.v2 **2) / point.w2) * N2
        # c = u2 * N2
        c = point.u2 * N2
        # d = b_u（即B_u）
        d = bu
        # e = - (v2/w2) * b_u
        e = - (point.v2 / point.w2) * bu

        # 填充系数矩阵A
        A[i] = [a, b, c, d, e]

        # 计算残差值，Q = N1*point.v1 - N2*point.v2 - B_v，残差l=Q
        l = N1 * point.v1 - N2 * point.v2 - mu*bu
        # TODO: 填充残差向量L，是否取负？
        # 事实证明，不取负是对的，课本P85
        L[i] = l
        
    
    # 6. 已经得到了系数矩阵和残差矩阵，那么可以开始求解法方程了。得到的解向量就是[delta_phi2, delta_omega2, delta_kappa2, delta_mu, delta_gamma]
    dX = np.linalg.inv(A.T @ A) @ A.T @ L # 注意这里的inv在linalg模块下面
    delta_phi2, delta_omega2, delta_kappa2, delta_mu, delta_gamma = dX.flatten()

    # 7. 更新相对定向元素
    phi2 += delta_phi2
    omega2 += delta_omega2
    kappa2 += delta_kappa2
    mu += delta_mu
    gamma += delta_gamma
    bv=mu*bu
    bw=gamma*bu


    if iteration >= max_iterations:
        print(f"已达到最大迭代次数{max_iterations}，但未收敛")
        break
# 角度归一化（关键：防止角度超过±π导致三角函数失真）
phi2 = np.mod(phi2 + np.pi, 2*np.pi) - np.pi
omega2 = np.mod(omega2 + np.pi, 2*np.pi) - np.pi
kappa2 = np.mod(kappa2 + np.pi, 2*np.pi) - np.pi
print(f"迭代完成，迭代次数为{iteration}")
print("五参数: φ:{:.8f},ω:{:.8f},κ:{:.8f},μ:{:.8f},γ:{:.8f}".format(phi2,omega2,kappa2,mu,gamma))
print("bu:{:.4f},bv:{:.4f},bw:{:.4f}".format(bu,bv,bw))
# 输出最后一轮的N1N2
print("N1:{:.4f},N2:{:.4f}".format(N1,N2))



# 额外计算模型点坐标，可以给下一步绝对定向提供输入数据
for point in points:
    # 重新计算当前点的N1/N2（每个点专属，避免复用最后一个点的值）
    denom = point.u1 * point.w2 - point.u2 * point.w1
    if abs(denom) < 1e-12:
        denom = 1e-12
    N1 = (bu * point.w2 - gamma*bu * point.u2) / denom  # bw=gamma*bu
    N2 = (bu * point.w1 - gamma*bu * point.u1) / denom
    bv = mu * bu  # 最终收敛后的bv
    
    # 计算模型点坐标
    point.X = N1 * point.u1
    point.Y = 0.5 * (N1 * point.v1 + N2 * point.v2 + bv)
    point.Z = f + N1 * (-f)  
    
# 输出模型点坐标
print("\n模型点坐标（X, Y, Z）：")
for i, point in enumerate(points):
    print(f"点{i+1}: {point.X:.6f}, {point.Y:.6f}, {point.Z:.6f}")
