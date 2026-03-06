# 一个点类，包含了其地面点坐标，左片的像点坐标，右片的像点坐标
class Point:
    def __init__(self,  X, Y, Z, left_x, left_y, right_x, right_y):
        self.X = X
        self.Y = Y
        self.Z = Z
        self.left_x = left_x
        self.left_y = left_y
        self.right_x = right_x
        self.right_y = right_y
        # 还有几个像空辅坐标
        self.u1 = None
        self.v1 = None
        self.w1 = None
        self.u2 = None
        self.v2 = None
        self.w2 = None
    