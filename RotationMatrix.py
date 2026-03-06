import numpy as np

def element_to_matrix(phi, omega, kappa):
    '''
    从外方位元素（phi, omega, kappa）计算旋转矩阵的函数
    公式在课本P46，公式如下：
    a1 = cosφcosκ - sinφsinωsinκ    a2 = -cosφsinκ - sinφsinωcosκ    a3 = -sinφcosω
    b1 = cosωsinκ                   b2 = cosωcosκ                   b3 = -sinω
    c1 = sinφcosκ + cosφsinωsinκ    c2 = -sinφsinκ + cosφsinωcosκ    c3 = cosφcosω
    旋转矩阵结构：
    [
        [a1, a2, a3],
        [b1, b2, b3],
        [c1, c2, c3]
    ]
    参数：
        phi, omega, kappa: 外方位角元素（弧度）
    返回：
        3x3 旋转矩阵
    '''
    # 计算各角度的正余弦值
    c_phi, s_phi = np.cos(phi), np.sin(phi)
    c_omega, s_omega = np.cos(omega), np.sin(omega)
    c_kappa, s_kappa = np.cos(kappa), np.sin(kappa)

    # 按正确公式计算旋转矩阵各元素
    a1 = c_phi * c_kappa - s_phi * s_omega * s_kappa
    a2 = -c_phi * s_kappa - s_phi * s_omega * c_kappa
    a3 = -s_phi * c_omega

    b1 = c_omega * s_kappa
    b2 = c_omega * c_kappa
    b3 = -s_omega

    c1 = s_phi * c_kappa + c_phi * s_omega * s_kappa
    c2 = -s_phi * s_kappa + c_phi * s_omega * c_kappa
    c3 = c_phi * c_omega
    # 构造并返回旋转矩阵
    return np.array([
        [a1, a2, a3],
        [b1, b2, b3],
        [c1, c2, c3]
    ])

def matrix_to_element(R):
    '''
    从旋转矩阵反解外方位角元素（phi, omega, kappa）的函数
    逆过程对应element_to_matrix，公式推导自课本P46
    参数：
        R: 3x3 旋转矩阵（对应element_to_matrix的输出）
    返回：
        phi, omega, kappa: 角元素（弧度）
    '''
    # 提取旋转矩阵元素
    a3 = R[0, 2]
    b3 = R[1, 2]
    c3 = R[2, 2]
    b1 = R[1, 0]
    b2 = R[1, 1]
    
    # 1. 计算omega（ω）
    omega = -np.arcsin(b3)
    c_omega = np.cos(omega)
    
    # 避免cos(omega)为0的特殊情况
    if abs(c_omega) < 1e-12:
        c_omega = 1e-12
    
    # 2. 计算phi（φ）
    phi = np.arctan2(-a3 / c_omega, c3 / c_omega)
    
    # 3. 计算kappa（κ）
    kappa = np.arctan2(b1 / c_omega, b2 / c_omega)
    
    return phi, omega, kappa


