# 使用PPT上的算例进行检验
from point import Point
from RotationMatrix import element_to_matrix
import numpy as np



# ==============数据读取模块==============

# 内方位元素
f=0.152 #焦距单位是m
x0,y0=0.0,0.0 

# 给外方位元素赋值
(X_S1,Y_S1,Z_S1,phi1,omega1,kappa1,
X_S2,Y_S2,Z_S2,phi2,omega2,kappa2)=(
    4999.770,4999.729,2000.002,0.000215,0.0291,0.0952,
    5896.702,5068.735,2050.635,0.0143,0.0463,0.1104
    )
# 给每个点的像点坐标赋值
points=[]
points.append(Point(0,0,0,51.758,81.555,-39.953,78.463))
points.append(Point(0,0,0,14.618,-0.231,-7.602,0.036))
points.append(Point(0,0,0,49.880,-0.792,-42.201,-1.022))
points.append(Point(0,0,0,86.243,-1.346,-7.671,-2.112))
points.append(Point(0,0,0,48.135,-79.962,-44.438,-79.736))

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
    r_cam_left = np.array([point.left_x, point.left_y, -f*1000]) # 注意！！焦距是mm
    r_aux_left = R_left @ r_cam_left  
    point.u1, point.v1, point.w1 = r_aux_left

    # 右片：用 R2 转到像空辅
    r_cam_right = np.array([point.right_x, point.right_y, -f*1000])
    r_aux_right = R_right @ r_cam_right 
    point.u2, point.v2, point.w2 = r_aux_right

# 4. 计算每个点对应的比例系数N1,N2
N1s=[]
N2s=[]
for point in points:
    denom = point.u1 * point.w2 - point.u2 * point.w1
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

# 最后打印计算结果
# 基线长度
print("基线长度(B_u,B_v,B_w):{:.3f},{:.3f},{:.3f}".format(B_u,B_v,B_w))
print("以下是各点的像空辅坐标")
for i,point in enumerate(points):
    print("点{}: u1={:.3f}, v1={:.3f}, w1={:.3f}, u2={:.3f}, v2={:.3f}, w2={:.3f}".format(i+1,point.u1,point.v1,point.w1,point.u2,point.v2,point.w2))
print("以下是各点的比例系数N1,N2")
for i,point in enumerate(points):
    print("点{}: N1={:.3f}, N2={:.3f}".format(i+1,N1s[i],N2s[i]))
print("以下是各点的地面坐标")
for i,point in enumerate(points):
    print("点{}: X={:.3f}, Y={:.3f}, Z={:.3f}".format(i+1,point.X,point.Y,point.Z))
