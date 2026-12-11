# this is the implementation of A Class of C2 Interpolating Splines by Cem Yuksel

# Note:: the points should be different. If it is exactly the same, might have nan or 0/0
import numpy as np
from typing import Iterable

import matplotlib.pyplot as plt
# this implementation includes 4 methods:
# Bezier = 0
# Circular = 1
# Elliptical = 2
# Hybrid = 3
def is_real(x):
    return isinstance(x, float) or isinstance(x, int)

class TimeS_MonotonousMapper(): # this is to realize a monotonous increasing mapping between time T and theta
    def __init__(self,t0,t1,t2,s0,s1,s2) :
        s1_abs = s1  - s0  
        s2_abs = s2  - s0 
        self.s1_abs = s1_abs
        self.s2_abs = s2_abs
        self.t0 = t0
        self.t1 = t1
        self.t2 = t2
        self.slope_1 = s1_abs/(t1-t0)
        self.slope_2 = (s2-s1)/(t2-t1)
        
        if self.slope_1==self.slope_2:
            self.stright_line = True
        else:
            self.stright_line = False
        if self.stright_line == False:
            if self.slope_1<self.slope_2:
                abs_t_1 = self.t1 - self.t0
                abs_t_2 = self.t2 - self.t0

                Z_jerk = (s2_abs-s1_abs*abs_t_2/(abs_t_1))/(abs_t_2**3/6-1/2*abs_t_1*abs_t_2**2+1/2*abs_t_2*abs_t_1**2-1/6*abs_t_1**3)
                self.Z_jerk = Z_jerk
            else:
                abs_t_1 = self.t1 - self.t0
                abs_t_2 = self.t2 - self.t0
                Z_jerk = ((s2_abs-s1_abs)*abs_t_1/(abs_t_2-abs_t_1)-s1_abs)*6/(abs_t_1**3)
                self.Z_jerk = Z_jerk
    def __call__(self, t) :

        if self.stright_line == True:
            ss = (t-self.t0)*self.slope_1
            return ss 
        else:
            if self.slope_1<self.slope_2:
                if t<=self.t1:
                    ss = (t-self.t0)*self.slope_1
                if t>self.t1:
                    t_temp = t-self.t0
                    t1_temp = self.t1-self.t0
                    t2_temp = self.t2-self.t0

                    ss = self.Z_jerk/6*t_temp**3-1/2*self.Z_jerk*t1_temp*t_temp**2+(self.s1_abs/(t1_temp)+self.Z_jerk/2*t1_temp**2)*t_temp-self.Z_jerk/6*t1_temp**3
            else:
                if t>=self.t1: 
                    ss  = self.s1_abs+(t-self.t1)*self.slope_2
                if t< self.t1: 
                    t_temp = t-self.t0
                    t1_temp = self.t1-self.t0
                    t2_temp = self.t2-self.t0
                    # theta = -self.Z_jerk*(t_temp**3)/6+self.Z_jerk*t1_temp/2*(t_temp**2)+((np.pi/(2*(t2_temp-t1_temp))-self.Z_jerk/2*t1_temp**2))*t_temp+np.pi/2+self.Z_jerk/6*t1_temp**3-np.pi/2*t1_temp/(t2_temp-t1_temp)
                    ss = -self.Z_jerk*(t_temp**3)/6+self.Z_jerk*t1_temp/2*(t_temp**2)+(((self.s2_abs-self.s1_abs)/(t2_temp-t1_temp)-self.Z_jerk/2*t1_temp**2))*t_temp+self.s1_abs+self.Z_jerk/6*t1_temp**3-(self.s2_abs-self.s1_abs)*t1_temp/(t2_temp-t1_temp)
            return ss


class QuadraticBezierInterpolation():
    """
    quadratic Bezier interpolation
    Usage:
        interp = QuadraticBezierInterpolation(x, y, z)
        interp(t) # 0<=t<=1  ###this time range is important!!!
    Example:
        x, y, z = np.array([[0, 0], [1, 1], [2, 3]])
        interp = QuadraticBezierInterpolation(x, y, z)
        X = np.linspace(0, 1, 100)
        Y = interp(X)
        plt.plot(Y[:, 0], Y[:, 1])
        plt.show()
    """

    def __init__(self, p0, p1, p2):
        self.pts = np.asarray((p0, p1, p2))

        ti = np.roots([np.linalg.norm(p2-p0)**2,
                      3*np.dot(p2-p0, p0-p1),
                      np.dot(3*p0-2*p1-p2, p0-p1),
                      -np.linalg.norm(p0-p1)**2])
        # print("hello")
        # print(ti)
        for i in ti:
            # print(i)
            if isinstance(i, complex) and abs(i.imag) < 0.01:
                i = i.real
                if i > 0 and i < 1:
                    ti = i
                    break
            if isinstance(i, float):
                if i >= 0 and i <= 1:
                    ti = i
                    break
        if(isinstance(ti, float) == False):
            raise Exception(f"Error compute t_i:{ti}")

        self.b1 = (p1-(1-ti)**2*p0-ti**2*p2)/(2*(1-ti)*ti) # this is where the second control point is!
        self.ti = ti #this is the time to reach the second via point!

    def __call__(self, t: float):
        
        if is_real(t):
            if (t>1) or (t<0):
                print("this local parameter t should be 0<=t<=1")
            p0 = self.pts[0]
            p2 = self.pts[2]
            return (1-t)**2 * p0+2*(1-t)*t * self.b1 + t**2*p2
        elif isinstance(t, Iterable):
            return np.asarray([self(i) for i in t])
        else:
            raise NotImplementedError("type error")
def round_to_pn_1(a):
    if a >1:
        return 1
    elif a<-1:
        return -1
    else:
        return a


class CircleInterpolation():
    # this part is circle interpolation 
    # it should work in higher dimension 
    def __init__(self, p0, p1, p2):
        self.pts = np.asarray((p0, p1, p2))
        A_2 = (p0-p1).dot(p0-p1)
        C_2 = (p2-p1).dot(p2-p1)
        B = (p0-p1).dot(p2-p1)
        if (A_2*C_2-B**2)/(A_2*C_2)>0.001:
            self.same_line = False
        else:
            self.same_line = True

        # need to verify if the three points are on the same line : by 1-cos^2
        if self.same_line == False:
            alpha_1 = (2*A_2*C_2-2*B*C_2)/(4*A_2*C_2-4*B**2)
            beta_1 = (2*A_2*C_2-2*B*A_2)/(4*A_2*C_2-4*B**2)
            unbiased_R_from_P1 = alpha_1*(p0-p1)+beta_1*(p2-p1)
            R = np.sqrt(unbiased_R_from_P1.dot(unbiased_R_from_P1))
            center = p1+unbiased_R_from_P1
            self.center = center
            v_0 = p0-center
            v_1 = p1-center
            v_2 = p2-center
            self.v_0 = v_0
            self.v_1 = v_1
            self.v_2 = v_2
            v_perp_by_01 = v_0-v_0.dot(v_1)/((np.linalg.norm(v_1))**2)*v_1
            v_perp_by_01 = -v_perp_by_01


            v_perp_by_12 = v_2-v_1.dot(v_2)/((np.linalg.norm(v_1))**2)*v_1

            theta_1_pre = np.arccos(round_to_pn_1(v_0.dot(v_1)/(R*R))) 
            theta_2_pre = np.arccos(round_to_pn_1(v_1.dot(v_2)/(R*R)))
 
            # check if it is over 180 degree here:
            # check theta_1 :        
            special_line_1 = ((p0+p1)/2 - center)
            # check theta_2 :
            special_line_2 = ((p1+p2)/2 - center)
            if np.linalg.norm(special_line_1)>0:
                special_theta_1 = np.arccos(round_to_pn_1(v_2.dot(special_line_1)/(R*np.linalg.norm(special_line_1))))
                if (special_theta_1>=(theta_1_pre/2)):
                    theta_1 = theta_1_pre
                else:
                    theta_1 = 2*np.pi - theta_1_pre
            else:
                theta_1 = theta_1_pre

            if np.linalg.norm(special_line_2)>0:
                special_theta_2 = np.arccos(round_to_pn_1(v_0.dot(special_line_2)/(R*np.linalg.norm(special_line_2))))
                # print(special_theta_2)
                if (special_theta_2>=(theta_2_pre/2)):
                    theta_2 = theta_2_pre
                else:
                    theta_2 = 2*np.pi - theta_2_pre
            else:
                theta_2 = theta_2_pre      

            if theta_1>np.pi:
                v_perp_by_01 = -v_perp_by_01
            if theta_2>np.pi:
                v_perp_by_12 = -v_perp_by_12
            if (theta_1 == np.pi) and (theta_2 == np.pi):
                raise NotImplementedError("the theta value both pi")
            else:
                if theta_1 == np.pi:
                    v_perp = v_perp_by_12
                elif theta_2 == np.pi:
                    v_perp = v_perp_by_01
                else:
                    v_perp = v_perp_by_12

            self.v_perp = v_perp/np.linalg.norm(v_perp)*R



            self.theta_1 = theta_1
            self.theta_2 = theta_2
            
            self.theta_sum = theta_1 + theta_2
            self.ti = self.theta_1 / self.theta_sum #this is the time to reach the second via point! # map to 0-1

        else:
            self.segment_1 = (p1-p0)
            self.segment_2 = (p2-p1)
            self.length_1 = np.linalg.norm(self.segment_1)
            self.length_2 = np.linalg.norm(self.segment_2)
            self.ti = self.length_1/(self.length_1 + self.length_2)
            self.starting_point = p0
            
    def __call__(self, t: float):
        
        if is_real(t):
            if (t>1) or (t<0):
                print("this local parameter t should be 0<=t<=1")
 
            if self.same_line == False:
                return self.center + np.cos(self.theta_sum*t-self.theta_1)*self.v_1 + np.sin(self.theta_sum*t-self.theta_1)*self.v_perp
            else:
                ti = self.length_1/(self.length_1+self.length_2)
                if t<ti:
                    return self.starting_point+self.segment_1*t/ti
                else:
                    return self.starting_point+self.segment_1+self.segment_2*(t-ti)/(1-ti)

        elif isinstance(t, Iterable):
            return np.asarray([self(i) for i in t])
        else:
            raise NotImplementedError("type error")

# the ellipse is solved by bisection
def solv_perp_vector(v1,v2): # rotate v1 to the direction which perpendicular to v2
    p_perp = (v1) - (v1).dot(v2)/(np.linalg.norm(v2)**2)*(v2)
    return p_perp
def solv_mid_vector(v1,v2): # solve the vector at the middle of v1 and v2
    mid = v1/np.linalg.norm(v1) + v2/np.linalg.norm(v2)
    mid = mid/np.linalg.norm(mid)
    return mid
def solv_projection_vector(v1,v2): # project v1 onto v2
    return v1.dot(v2)/(np.linalg.norm(v2)**2)*v2
def solv_theta(v1,v2):
    return np.arccos(round_to_pn_1(v1.dot(v2)/(np.linalg.norm(v1)*np.linalg.norm(v2))))
def max_in_2(a,b):
    if a>b:
        return a
    else:
        return b

def linear_interp_time_by_dt(t0,t1,dt): # start from t0, end at t1
    return np.arange(t0, t1, dt)
    # return np.arange(t0, t1+0.1*dt, dt)

class EllipseInterpolation():
    def __init__(self, p0, p1, p2):
        self.pts = np.asarray((p0, p1, p2))
        A_2 = (p0-p1).dot(p0-p1)
        C_2 = (p2-p1).dot(p2-p1)
        B = (p0-p1).dot(p2-p1)
        if (A_2*C_2-B**2)/(A_2*C_2)>0.001:
            self.same_line = False
        else:
            self.same_line = True
        if self.same_line == True:
            self.segment_1 = (p1-p0)
            self.segment_2 = (p2-p1)
            self.length_1 = np.linalg.norm(self.segment_1)
            self.length_2 = np.linalg.norm(self.segment_2)
            self.ti = self.length_1/(self.length_1 + self.length_2)
            self.starting_point = p0
        else:
            p_mid = p1
            if np.linalg.norm(p0-p1)>=np.linalg.norm(p2-p1) :
                self.inverse = False
                p_far = p0
                p_near = p2
            else:
                self.inverse = True
                p_far = p2
                p_near = p0
            # p_perp = (p_near-p_far) - (p_near-p_far).dot(p_mid-p_far)/(np.linalg.norm(p_mid-p_far)**2)*(p_mid-p_far)
            v_perp = solv_perp_vector(p_near-p_far,p_mid-p_far)

            # begin of bisection
            v_start = v_perp
            v_end = p_near-p_far
            while True:
                v_mid = solv_mid_vector(v_start,v_end)
                ax1 =  solv_perp_vector(p_mid-p_far,v_mid)
                p_center = p_far+solv_projection_vector(p_mid-p_far,v_mid)
                ax2 = solv_projection_vector(p_mid-p_far,v_mid)
                ax2 = -ax2

                p_to_verify = (p_near-p_center)
                p_to_verify
                proj_ax1 = np.linalg.norm(solv_projection_vector(p_to_verify,ax1))/np.linalg.norm(ax1)
                proj_ax2 = np.linalg.norm(solv_projection_vector(p_to_verify,ax2))/np.linalg.norm(ax2)
                if abs(proj_ax1**2+proj_ax2**2 - 1)<=0.001:
                    # print(proj_ax1)
                    # print(proj_ax2)
                    break
                else:
                    if proj_ax1**2+proj_ax2**2>1:
                        v_start = v_mid
                    if proj_ax1**2+proj_ax2**2<1:
                        v_end = v_mid

            # end of bisection
            self.p_center = p_center
            self.ax1 = ax1
            self.ax2 = ax2
 

            if self.inverse ==False:
                self.theta_1 = np.pi/2
                self.theta_2 = solv_theta((p_near - p_center),ax1)
                
            else:
                self.theta_1 = solv_theta((p_near - p_center),ax1)
                self.theta_2 = np.pi/2
            self.ti = self.theta_1/(self.theta_1+self.theta_2)  

    def theta_t_to_p_by_bisection(self,theta_t):
        direct_p = np.sin(theta_t)*self.ax1/np.linalg.norm(self.ax1)+np.cos(theta_t)* self.ax2/np.linalg.norm(self.ax2)
        d_max = max_in_2(np.linalg.norm(self.ax1),np.linalg.norm(self.ax2))
        d_min = 0
        while True:
            d_mid = (d_max+d_min)/2

            proj_ax1 = np.linalg.norm(solv_projection_vector(d_mid*direct_p,self.ax1))/np.linalg.norm(self.ax1)
            proj_ax2 = np.linalg.norm(solv_projection_vector(d_mid*direct_p,self.ax2))/np.linalg.norm(self.ax2)
            if abs(proj_ax1**2+proj_ax2**2 - 1)<=0.001:
                break
            else:
                if proj_ax1**2+proj_ax2**2>1:
                    d_max = d_mid                 
                if proj_ax1**2+proj_ax2**2<1:
                    d_min = d_mid
        return d_mid*direct_p
                 
        


    def __call__(self, t: float):
        if is_real(t):
            if (t>1) or (t<0):
                print("this local parameter t should be 0<=t<=1")
 
            if self.same_line == False:
 
                if self.inverse ==False:
                    theta_t = (self.theta_1+self.theta_2)*t
 
                    return self.p_center + self.theta_t_to_p_by_bisection(theta_t)
                else:
                    theta_t = (self.theta_1+self.theta_2)*(1-t)
 
                    return self.p_center + self.theta_t_to_p_by_bisection(theta_t)

            else:
                ti = self.length_1/(self.length_1+self.length_2)
                if t<ti:
                    return self.starting_point+self.segment_1*t/ti
                else:
                    return self.starting_point+self.segment_1+self.segment_2*(t-ti)/(1-ti)

        elif isinstance(t, Iterable):
            return np.asarray([self(i) for i in t])
        else:
            raise NotImplementedError("type error")
    
class HybridInterpolation():
    def __init__(self, p0, p1, p2):
        self.pts = np.asarray((p0, p1, p2))
        A_2 = (p0-p1).dot(p0-p1)
        C_2 = (p2-p1).dot(p2-p1)
        B = (p0-p1).dot(p2-p1)
        if (A_2*C_2-B**2)/(A_2*C_2)>0.001:
            self.same_line = False
        else:
            self.same_line = True
        if self.same_line == True:
            self.segment_1 = (p1-p0) 
            self.segment_2 = (p2-p1)
            self.length_1 = np.linalg.norm(self.segment_1)
            self.length_2 = np.linalg.norm(self.segment_2)
            self.ti = self.length_1/(self.length_1 + self.length_2)
            self.starting_point = p0
        else:
            interppp = CircleInterpolation(p0, p1, p2)
            if (interppp.theta_1<=np.pi/2) and (interppp.theta_2<=np.pi/2):
                self.interppp = interppp

            else:
                interppp = EllipseInterpolation(p0, p1, p2)
                self.interppp = interppp
            self.ti = self.interppp.ti


    def __call__(self, t: float):
        if is_real(t):
            if (t>1) or (t<0):
                print("this local parameter t should be 0<=t<=1")
 
            if self.same_line == False:
                # return self.center + np.cos(self.theta_sum*t-self.theta_1)*self.v_1 + np.sin(self.theta_sum*t-self.theta_1)*self.v_perp
                return self.interppp(t)
            else:
                ti = self.length_1/(self.length_1+self.length_2)
                if t<ti:
                    return self.starting_point+self.segment_1*t/ti
                else:
                    return self.starting_point+self.segment_1+self.segment_2*(t-ti)/(1-ti)

        elif isinstance(t, Iterable):
            return np.asarray([self(i) for i in t])
        else:
            raise NotImplementedError("type error")

class C2SplineInterpolation():
    def __init__(self, points, circle_join=False, interp=QuadraticBezierInterpolation):
        # circle_join =False means a curve and 
        # circle_join = True means a loop
        if(len(points) < 3):
            raise Exception("Too few points")
    
        self.circle_join = circle_join
        self.interp = interp
        self.points = points
        # num_points-1 segments, num_points-2 interp_func
        self.num_points = len(self.points)
        self.interp_func = [interp(self.points[i],self.points[i+1],self.points[i+2])  for i in range(len(self.points)-2)] #this is a lis of interpolation before the blending !
        
        self.s = [0] # this is a list for global time parameter, although interpolation do not need it 
        self.alpha = [1] #this is a list of gloable time step, although it is also not required for interpolation 
        # the length of the list should be same as length of point list 
        for i in range(len(self.points)-2): # iterate all the interpolation segments
            if (i ==0):
                self.s.append(self.s[-1]+self.alpha[-1]*self.interp_func[i].ti)
                self.s.append(self.s[-2]+self.alpha[-1])
            elif (i>0):
                alpha_new = (self.s[-1]-self.s[-2])/ self.interp_func[i].ti
                self.alpha.append(alpha_new)
                self.s.append(self.s[-2]+self.alpha[-1])
            else:
                raise Exception("wrong segment numbers")

 

        if circle_join:
            self.interp_func.append(interp(points[-2], points[-1], points[0]))
            alpha_new = (self.s[-1]-self.s[-2])/ self.interp_func[-1].ti
            self.alpha.append(alpha_new)
            self.s.append(self.s[-2]+self.alpha[-1])
            self.interp_func.append(interp(points[-1], points[0], points[1]))

    def call(self, n: int, t: float): # n is which interpolation segment, t is the local parameter always from 0 to 1 (even for circle and ellipse interpolation)
 
        return self.interp_func[n](t)

    def scaled_call(self, n: int, theta: float):
        # the original mapping is wrong 
        if isinstance(theta, Iterable):
            temp_blend_list = []
            for theta_one_number in theta:
                if is_real(theta_one_number):
                    if (theta_one_number<=np.pi/2) and (theta_one_number>=0):
                
                        t = self.interp_func[n].ti * theta_one_number/(np.pi/2)
                        
                    elif (theta_one_number>np.pi/2) and (theta_one_number<=np.pi):
                        t = self.interp_func[n].ti + (1-self.interp_func[n].ti) * (theta_one_number-np.pi/2)/(np.pi/2)
                    else:
                        raise Exception("wrong theta_one_number number")
                else:
                    raise Exception("Type Error")

                temp_blend_list.append(self.call(n, t))
            return np.asarray(temp_blend_list)
 
        elif is_real(theta):
            if (theta<=np.pi/2) and (theta>=0):
                
                t = self.interp_func[n].ti * theta/(np.pi/2)
                
            elif (theta>np.pi/2) and (theta<=np.pi):
                t = self.interp_func[n].ti + (1-self.interp_func[n].ti) * (theta-np.pi/2)/(np.pi/2)
            else:
                raise Exception("wrong theta number")

            # t = theta / np.pi # this one is wrong
        else:
            raise Exception("Type Error")

        return self.call(n, t)

    def blend(self, n: int, theta: float): #this is the blend/interpolation in theta space , we can have another in global parameter space
        """blend n-th and (n+1)-th segment, 0<theta<np.pi/2"""
 

        def _blend(n1, n2):
            # print("hello")
            if is_real(theta):
                return np.cos(theta)**2*self.scaled_call(n1, theta+np.pi/2) + np.sin(theta)**2 * self.scaled_call(n2, theta)
            elif isinstance(theta, Iterable):
                return np.asarray([self.blend(n, i) for i in theta])
            else:
                Exception("type Error")
        
        if (n == 0):
            if not self.circle_join:
                return self.scaled_call(0, theta)
            else:
                return _blend(self.num_points-1, 0)
        if (not self.circle_join) and (n == self.num_points - 2):
            return self.scaled_call(n-1, theta+np.pi/2)

        return _blend(n-1, n)

    def get_curve_sample_in_theta(self,theta):
        # interp_points_all = np.zeros((0,2))
        list_of_Y_segment = []
        if (self.circle_join == True):
            for i in range(len(self.points)):
                Y_segment = self.blend(i, theta) 
                # interp_points_all = np.vstack((interp_points_all,Y_segment))
                list_of_Y_segment.append(Y_segment[:-1,:])

            # interp_points_all = np.vstack((interp_points_all,Y_segment))
            interp_points_all = np.vstack(tuple(list_of_Y_segment) )
            return interp_points_all

        elif (self.circle_join == False):
            for i in range(len(self.points)-1):
                Y_segment = self.blend(i, theta) 
                # interp_points_all = np.vstack((interp_points_all,Y_segment))
                list_of_Y_segment.append(Y_segment[:-1,:])

            # interp_points_all = np.vstack((interp_points_all,Y_segment))
            interp_points_all = np.vstack(tuple(list_of_Y_segment) )
            return interp_points_all
        else:
            raise Exception("type Error")
    
    def get_curve_global_parameter_in_theta(self,theta):
        list_of_s_segment = []
        sampling_num = len(theta)
        if (self.circle_join == True):
            for i in range(len(self.points)):
                s_segment = np.linspace(self.s[i],self.s[i+1],sampling_num)
                # interp_points_all = np.vstack((interp_points_all,Y_segment))
                list_of_s_segment.append(s_segment[:-1])

            # interp_points_all = np.vstack((interp_points_all,Y_segment))
            time_points_all = np.hstack(tuple(list_of_s_segment) )
            return time_points_all

        elif (self.circle_join == False):
            for i in range(len(self.points)-1):
                s_segment = np.linspace(self.s[i],self.s[i+1],sampling_num)
                # interp_points_all = np.vstack((interp_points_all,Y_segment))
                list_of_s_segment.append(s_segment[:-1])

            # interp_points_all = np.vstack((interp_points_all,Y_segment))
            time_points_all = np.hstack(tuple(list_of_s_segment) )
            return time_points_all
        else: 
            raise Exception("type Error")
    # def get_curve_sample_in_theta_equal_dt_version(): #this function try to do interpolation with same dt
    #     pass
    # def get_curve_global_parameter_in_theta_equal_dt_version(): #this function try to do interpolation with same dt
    #     pass

    # def blend_time_theta_on_t_side_OLD_AND_WRONG(self,mapper1,mapper2,t): #n is which_segment it is # the out put theta is 0 to pi/2
    #     theta_out =  (np.cos(np.pi/2*((t-self.T_this)/(self.T_next-self.T_this)))**2)*(mapper1(t)-np.pi/2) + (np.sin(np.pi/2*((t-self.T_this)/(self.T_next-self.T_this)))**2)*mapper2(t)
    #     return theta_out 
    def blend_ss_theta_on_t_side(self,mapper1,mapper2,t,which_segment): #n is which_segment it is # the out put theta is 0 to pi/2
        ss_out =  (np.cos(np.pi/2*((t-self.T_this)/(self.T_next-self.T_this)))**2)*(mapper1(t)-(self.s[which_segment]-self.s[which_segment-1])) + (np.sin(np.pi/2*((t-self.T_this)/(self.T_next-self.T_this)))**2)*mapper2(t)
        return ss_out 

    # def blend_time_theta_on_theta_side(self,mapper1,mapper2,t): #n is which_segment it is 
    #     pass
    def get_curve_sample_in_time(self,T_customized_timestamp,dt): # this function is used to customized the time stamp and dt we want while maintaining c2 continuity 
        self.T_customized_timestamp = T_customized_timestamp
        global_time_array = linear_interp_time_by_dt(T_customized_timestamp[0],T_customized_timestamp[-1],dt)
        # be carefull that the np.arange might give wield result
        if global_time_array[-1]>T_customized_timestamp[-1]:
            global_time_array = global_time_array[:-1]
        self.global_time_array = global_time_array
        T_this = T_customized_timestamp[0]
        T_next = T_customized_timestamp[1]
        which_segment = 0
        point_temp_list = []
        for t in global_time_array:
            while t>T_next:
                which_segment=which_segment+1
                T_this = T_customized_timestamp[which_segment]
                self.T_this = T_this
                T_next = T_customized_timestamp[which_segment+1]
                self.T_next = T_next
                if T_next<T_this:
                    raise Exception("time stamp Error")

            if which_segment ==0:
 
                T_ss_mapper = TimeS_MonotonousMapper(T_customized_timestamp[which_segment],T_customized_timestamp[which_segment+1],T_customized_timestamp[which_segment+2],self.s[which_segment],self.s[which_segment+1],self.s[which_segment+2])
                ss = T_ss_mapper(t)
                theta = ss / (self.s[which_segment+1]-self.s[which_segment])*np.pi/2
 
            elif which_segment == (self.num_points-2) and( self.circle_join ==False):
                T_ss_mapper = TimeS_MonotonousMapper(T_customized_timestamp[which_segment-1],T_customized_timestamp[which_segment],T_customized_timestamp[which_segment+1],self.s[which_segment-1],self.s[which_segment],self.s[which_segment+1])
                # ss = T_ss_mapper(t)-np.pi/2
                ss = T_ss_mapper(t) - (self.s[which_segment]-self.s[which_segment-1])
                theta = ss/(self.s[which_segment+1]-self.s[which_segment])*np.pi/2
 
            elif which_segment == (self.num_points-1) and( self.circle_join ==True):
                T_ss_mapper = TimeS_MonotonousMapper(T_customized_timestamp[which_segment-1],T_customized_timestamp[which_segment],T_customized_timestamp[which_segment+1],self.s[which_segment-1],self.s[which_segment],self.s[which_segment+1])
                ss = T_ss_mapper(t)-(self.s[which_segment]-self.s[which_segment-1])
 
                theta = ss/(self.s[which_segment+1]-self.s[which_segment])*np.pi/2
 
            else:
                T_ss_mapper_1 = TimeS_MonotonousMapper(T_customized_timestamp[which_segment-1],T_customized_timestamp[which_segment],T_customized_timestamp[which_segment+1],self.s[which_segment-1],self.s[which_segment],self.s[which_segment+1])
                T_ss_mapper_2 = TimeS_MonotonousMapper(T_customized_timestamp[which_segment],T_customized_timestamp[which_segment+1],T_customized_timestamp[which_segment+2],self.s[which_segment],self.s[which_segment+1],self.s[which_segment+2])

                ss = self.blend_ss_theta_on_t_side(T_ss_mapper_1,T_ss_mapper_2,t,which_segment)
                theta = ss / (self.s[which_segment+1]-self.s[which_segment])*np.pi/2
 
            if theta>=np.pi/2:
                theta = np.pi/2
            if theta<=0:
                theta = 0
            point_temp = self.blend(which_segment,theta)
            point_temp_list.append(point_temp)
        return np.array(point_temp_list)        


    def  get_curve_global_parameter_in_time(self):  #this function returns the time stamps . 
        return self.global_time_array

class curve_position_velocity_acceleration_visualizer():
    def __init__(self,Y,T) : # Y is data points and T is the global parameter. calculate the position and acceleration numerically
        self.k = 2 # this is the scale of arrow when ploting
        self.Y = Y
        self.T = T
        data_length = len(self.T)
        velocity_list = []
        for i in range(data_length-1):
            velocity_list.append((self.Y[i+1,:]-self.Y[i,:])/(self.T[i+1]-self.T[i]))
        velocity_all = np.vstack(tuple(velocity_list) )
        self.velocity_all = velocity_all
        acceleration_list = []
        for i in range(data_length-2):
            acceleration_list.append((velocity_all[i+1,:]-velocity_all[i,:])/(self.T[i+2]-self.T[i+1]))
        acceleration_all = np.vstack(tuple(acceleration_list) )
        self.acceleration_all = acceleration_all
        # to check the error:
        for i in range(len(acceleration_all)):
            if i == 300:
                print("i = 300")
            if abs(np.linalg.norm(acceleration_all[i])-np.linalg.norm(acceleration_all[i-1]))>10*np.linalg.norm(acceleration_all[i-1]):
                print("jump in acceleration")
    def get_data(self):
        return self.Y, self.T, self.velocity_all, self.acceleration_all
    
    def plot_figure_2D(self,via_points = None):
        plt.ion()
        x_min = np.max(self.Y[:,0])
        x_max = np.min(self.Y[:,0])
        x_range = x_max - x_min
        x_center = (x_max + x_min)/2
        y_min = np.max(self.Y[:,1])
        y_max = np.min(self.Y[:,1])
        y_range = y_max-y_min
        y_center = (y_max+y_min)/2

        for i in range(2,len(self.T)):
            plt.cla()
            plt.xlim([x_center-self.k*x_range, x_center+self.k*x_range])
            plt.ylim([y_center-self.k*y_range, y_center+self.k*y_range])
            plt.plot(self.Y[:,0],self.Y[:,1])
            plt.plot(self.Y[i,0],self.Y[i,1],marker="o", markersize=5, markeredgecolor="red", markerfacecolor="green")
            plt.arrow(self.Y[i,0],self.Y[i,1],self.velocity_all[i-1,0],self.velocity_all[i-1,1],head_length=np.linalg.norm(self.velocity_all[i-1,:]),length_includes_head=True,shape='full')
            plt.arrow(self.Y[i,0],self.Y[i,1],self.acceleration_all[i-2,0],self.acceleration_all[i-2,1],head_length=np.linalg.norm(self.acceleration_all[i-2,:]),length_includes_head=True,shape='full')
            
            if not (via_points is None):
                plt.scatter(via_points[:,0],via_points[:,1])

            
            plt.pause(self.T[i]-self.T[i-1])
            

        plt.ioff()
        plt.show()

    def plot_figure_3D(self,via_points = None):
        plt.ion()
        x_min = np.max(self.Y[:,0])
        x_max = np.min(self.Y[:,0])
        x_range = x_max - x_min
        x_center = (x_max + x_min)/2
        y_min = np.max(self.Y[:,1])
        y_max = np.min(self.Y[:,1])
        y_range = y_max-y_min
        y_center = (y_max+y_min)/2
        z_min = np.max(self.Y[:,2])
        z_max = np.min(self.Y[:,2])
        z_range = z_max-z_min
        z_center = (z_max+z_min)/2

        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')

 

        for i in range(2,len(self.T)):
            ax.cla()
 
            ax.plot(self.Y[:,0],self.Y[:,1],self.Y[:,2])
            ax.scatter(self.Y[i,0],self.Y[i,1],self.Y[i,2])
            ax.quiver(self.Y[i,0],self.Y[i,1],self.Y[i,2],self.velocity_all[i-1,0],self.velocity_all[i-1,1],self.velocity_all[i-1,2],length=1*np.linalg.norm(self.velocity_all[i-1,:]) ,color = "red")
            ax.quiver(self.Y[i,0],self.Y[i,1],self.Y[i,2],self.acceleration_all[i-2,0],self.acceleration_all[i-2,1],self.acceleration_all[i-2,2],length=1*np.linalg.norm(self.acceleration_all[i-2,:]) ,color = "black")
            # plt.pause(self.T[i]-self.T[i-1])
            # print(self.velocity_all[i-1,:])
            if not (via_points is None):
                # ax.scatter(via_points[:,0],via_points[:,1],via_points[:,2],marker="o", markersize=5,  markerfacecolor="green")
                ax.scatter(via_points[:,0],via_points[:,1],via_points[:,2] )
            
            # plt.pause(0.001)
            # fig.canvas.draw() 
            fig.canvas.flush_events() 
            

        plt.ioff()
        plt.show()


def main1():
    # pts = np.array([[0, 0], [1, 3], [-1, 0], [3, 1], [4, 0], [5, 1]])
    pts = np.array([[0, 0,1], [1, 3,2], [-1, 0,3], [3, 1,4], [4, 0,1.1], [5, 1,1.213],[6, 1.5,2.213]])
    # pts = np.array([[0, 0,1], [1, 3,2], [-1, 0,3], [3, 1,4], [4, 0,1.1], [5, 1,1.213]])
    # pts = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3]])

    ax = plt.figure().add_subplot(projection='3d')
    ax.scatter(pts[:, 0], pts[:, 1],pts[:, 2])

    # plt.scatter(pts[:, 0], pts[:, 1])
    # interp = C2SplineInterpolation(pts,circle_join=False, interp=QuadraticBezierInterpolation)
    interp = C2SplineInterpolation(pts,circle_join=True, interp=QuadraticBezierInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=CircleInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=EllipseInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=HybridInterpolation)
    X = np.linspace(0, np.pi/2, 100)
    Y = interp.get_curve_sample_in_theta(X)
    T = interp.get_curve_global_parameter_in_theta(X)
    # plt.plot(Y[:, 0], Y[:, 1])
    ax.plot(Y[:, 0], Y[:, 1], Y[:, 2])

    plt.show()

    vis = curve_position_velocity_acceleration_visualizer(Y,T)
    vis.plot_figure_3D()
    # vis.plot_figure_2D()
def main2():
    # pts = np.array([[0, 0], [1, 3], [-1, 0], [3, 1], [4, 0], [5, 1]])
    # pts = np.array([[0, 0,1], [1, 3,2], [-1, 0,3], [3, 1,4], [4, 0,1.1], [5, 1,1.213]])
    # pts = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3]])
    pts = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3],[-2, -3],[-3,-4],[-1,-4]])

    # ax = plt.figure().add_subplot(projection='3d')
    # ax.scatter(pts[:, 0], pts[:, 1],pts[:, 2])

    plt.scatter(pts[:, 0], pts[:, 1])
    interp = C2SplineInterpolation(pts,circle_join=True, interp=QuadraticBezierInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=CircleInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=EllipseInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=HybridInterpolation)
    X = np.linspace(0, np.pi/2, 100)
    Y = interp.get_curve_sample_in_theta(X)
    T = interp.get_curve_global_parameter_in_theta(X)
    plt.plot(Y[:, 0], Y[:, 1])
    # ax.plot(Y[:, 0], Y[:, 1], Y[:, 2])

    plt.show()

    vis = curve_position_velocity_acceleration_visualizer(Y,T)
    # vis.plot_figure_3D()
    vis.plot_figure_2D()
def main3():
    t_interp = TimeS_MonotonousMapper(1,4,5,0,2,6)
    tt = np.linspace(1,5,200)
    thetttta = np.array([t_interp(t) for t in tt])
    plt.plot(tt, thetttta)
    plt.show()
def main4 ():
    pts = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3],[-2, -3],[-3,-4],[-1,-4]])
    T_custom = np.array([-1,2,5,8,9,12,15,16])*0.5
    # T_custom = np.array([-1,2,5,8,11,14])
    #########T_custom = np.array([-1,2,5,8,9,15])
    # T_custom = np.array([-1,2,5,8,9])
    dt = 0.04
    plt.scatter(pts[:, 0], pts[:, 1])
    # interp = C2SplineInterpolation(pts,circle_join=False, interp=QuadraticBezierInterpolation)
    interp = C2SplineInterpolation(pts,circle_join=True, interp=QuadraticBezierInterpolation)
    # T_custom = interp.s
    Y = interp.get_curve_sample_in_time(T_custom,dt)
    T = interp.get_curve_global_parameter_in_time()
    plt.plot(Y[:, 0], Y[:, 1])
    plt.show()
    vis = curve_position_velocity_acceleration_visualizer(Y,T)
    vis.plot_figure_2D(via_points = pts)
def main5():
    interptt =  TimeS_MonotonousMapper(1,2,5,0,1,10) 
    # interptt =  TimeS_MonotonousMapper(1,2,5,0,9,10) 
    tt = np.linspace(1,5,200)
    sssss = np.array([interptt(t) for t in tt])
    plt.plot(tt, sssss)
    plt.show()
def main6():
    # pts = np.array([[0, 0], [1, 3], [-1, 0], [3, 1], [4, 0], [5, 1]])
    pts = np.array([[0, 0,1], [1, 3,2], [-1, 0,3], [3, 1,4], [4, 0,1.1], [5, 1,1.213],[6, 1.5,2.213]])
    # T_custom = np.array([-1,2,5,8,9,12,15,16])
    T_custom = np.array([-1,2,5,8,10,12,15])
    # pts = np.array([[0, 0,1], [1, 3,2], [-1, 0,3], [3, 1,4], [4, 0,1.1], [5, 1,1.213]])
    # pts = np.array([[1, 0], [0, 1], [-1, 0], [-1, -3]])

    ax = plt.figure().add_subplot(projection='3d')
    ax.scatter(pts[:, 0], pts[:, 1],pts[:, 2])

    # plt.scatter(pts[:, 0], pts[:, 1])
    # interp = C2SplineInterpolation(pts,circle_join=False, interp=QuadraticBezierInterpolation)
    interp = C2SplineInterpolation(pts,circle_join=False, interp=QuadraticBezierInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=CircleInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=EllipseInterpolation)
    # interp = C2SplineInterpolation(pts,circle_join=True, interp=HybridInterpolation)
    dt = 0.04
    Y = interp.get_curve_sample_in_time(T_custom,dt)
    # X = np.linspace(0, np.pi/2, 100)
    # Y = interp.get_curve_sample_in_theta(X)
    T = interp.get_curve_global_parameter_in_time()
    # plt.plot(Y[:, 0], Y[:, 1])
    ax.plot(Y[:, 0], Y[:, 1], Y[:, 2])

    plt.show()

    vis = curve_position_velocity_acceleration_visualizer(Y,T)
    vis.plot_figure_3D(via_points = pts) # draw the via_points 
    # vis.plot_figure_2D() 

if __name__ == "__main__":
    # main1()
    # main2()
    # main3()
    # main4()
    # main5()
    main6()
