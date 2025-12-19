import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from std_msgs.msg import Float32MultiArray
import csv
import math
import numpy as np
import os

def normalize_angle(angle):
    """각도를 -pi ~ pi 사이로 정규화"""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle

class RacingDriver(Node):
    def __init__(self):
        super().__init__('racing_driver_node')
        
        # ==========================================================
        # 1. 설정 및 경로
        # ==========================================================
        self.team_name = "Bolide"
        self.csv_path = os.path.expanduser('~/msc_ws/csv/optimal_waypoints_final.csv')
        
        # ==========================================================
        # 2. 차량 제원
        # ==========================================================
        self.dist_center_to_front = 0.5   
        self.wheelbase = 1.023            
        self.max_steer_angle = math.radians(20.0) 
        self.max_speed_ms = 56.0 / 3.6            
        
        # ==========================================================
        # 3. 제어 파라미터 (Kanayama Gains)
        # ==========================================================
        self.K_x = 1.0 
        self.K_y = 0.1  
        self.K_theta = 0.85
        
        # 속도 제어 (곡률 기반)
        self.target_speed_straight = 17.0 
        self.target_speed_corner = 13.0   
        self.curvature_threshold = 0.06   
        self.preview_distance = 25.0      
        
        # ==========================================================
        # 4. 초기화
        # ==========================================================
        self.last_idx = 0 
        self.is_initialized = False 

        self.x = 0.0; self.y = 0.0; self.yaw = 0.0; self.v = 0.0
        
        self.waypoints = self.load_waypoints(self.csv_path)
        
        # 곡률 미리 계산
        self.wp_curvature = self.calculate_curvature_profile(self.waypoints)
        
        self.control_pub = self.create_publisher(Vector3Stamped, '/mobile_system_control/control_msg', 10)
        self.subscription = self.create_subscription(Float32MultiArray, '/mobile_system_control/ego_vehicle', self.status_callback, 10)
        
        self.get_logger().info("Racing Driver Started (Kanayama Control only)...")
        
    def load_waypoints(self, file_path):
        points = []
        try:
            with open(file_path, 'r') as f:
                reader = csv.reader(f)
                next(reader) 
                for row in reader:
                    points.append([float(row[0]), float(row[1])])
            return np.array(points)
        except Exception:
            return np.array([])

    def calculate_curvature_profile(self, waypoints):
        n_points = len(waypoints)
        curvatures = np.zeros(n_points)
        for i in range(n_points):
            prev_idx = (i - 1) % n_points
            next_idx = (i + 1) % n_points
            
            dx1 = waypoints[i][0] - waypoints[prev_idx][0]
            dy1 = waypoints[i][1] - waypoints[prev_idx][1]
            yaw1 = math.atan2(dy1, dx1)
            
            dx2 = waypoints[next_idx][0] - waypoints[i][0]
            dy2 = waypoints[next_idx][1] - waypoints[i][1]
            yaw2 = math.atan2(dy2, dx2)
            
            diff_yaw = normalize_angle(yaw2 - yaw1)
            ds = np.hypot(dx2, dy2)
            if ds < 0.001: ds = 0.001
            
            curvatures[i] = abs(diff_yaw / ds)
        return curvatures

    def status_callback(self, msg):
        data = msg.data
        if len(data) < 4: return 
        self.x = float(data[0]); self.y = float(data[1])
        self.yaw = float(data[2]); self.v = float(data[3])
        self.compute_control()

    def compute_control(self):
        if len(self.waypoints) == 0: return

        # 1. Reference State Generation
        dist_rear = self.wheelbase - self.dist_center_to_front
        rx = self.x - dist_rear * math.cos(self.yaw)
        ry = self.y - dist_rear * math.sin(self.yaw)
        
        # 1-1. Nearest Point Search (Hybrid)
        min_dist = float('inf')
        min_idx = 0
        
        if not self.is_initialized:
            dists = np.hypot(self.waypoints[:, 0] - rx, self.waypoints[:, 1] - ry)
            min_idx = np.argmin(dists)
            self.last_idx = min_idx
            self.is_initialized = True
        else:
            search_range = 50 
            search_len = len(self.waypoints)
            min_idx = self.last_idx 
            for i in range(search_range):
                curr_idx = (self.last_idx + i) % search_len
                dist = np.hypot(self.waypoints[curr_idx][0] - rx, self.waypoints[curr_idx][1] - ry)
                if dist < min_dist:
                    min_dist = dist; min_idx = curr_idx
            self.last_idx = min_idx

        # ----------------------------------------------------------
        # Curvature-based Speed Planning (Preview)
        # ----------------------------------------------------------
        check_idx = min_idx
        accumulated_dist = 0.0
        max_curvature_in_preview = 0.0
        
        while accumulated_dist < self.preview_distance:
            k = self.wp_curvature[check_idx]
            if k > max_curvature_in_preview:
                max_curvature_in_preview = k
            
            next_idx = (check_idx + 1) % len(self.waypoints)
            dist_step = np.hypot(self.waypoints[next_idx][0] - self.waypoints[check_idx][0],
                                 self.waypoints[next_idx][1] - self.waypoints[check_idx][1])
            accumulated_dist += dist_step
            check_idx = next_idx
            if check_idx == min_idx: break
        
        if max_curvature_in_preview > self.curvature_threshold:
            ref_v = self.target_speed_corner
        else:
            ref_v = self.target_speed_straight

        # 1-2. Reference Point Calculation (Kanayama)
        target_idx = (min_idx + 3) % len(self.waypoints)
        next_idx = (target_idx + 1) % len(self.waypoints)
        
        ref_x = self.waypoints[target_idx][0]
        ref_y = self.waypoints[target_idx][1]
        
        dx = self.waypoints[next_idx][0] - ref_x
        dy = self.waypoints[next_idx][1] - ref_y
        ref_yaw = math.atan2(dy, dx)
        
        dist_seg = np.hypot(dx, dy)
        if dist_seg < 0.001: dist_seg = 0.001
        
        prev_idx = (target_idx - 1) % len(self.waypoints)
        prev_yaw = math.atan2(ref_y - self.waypoints[prev_idx][1], 
                              ref_x - self.waypoints[prev_idx][0])
        diff_yaw = normalize_angle(ref_yaw - prev_yaw)
        
        ref_omega = (diff_yaw / dist_seg) * ref_v

        # 2. Error Calculation
        ex_global = ref_x - rx
        ey_global = ref_y - ry
        etheta_global = normalize_angle(ref_yaw - self.yaw)
        
        xe = math.cos(self.yaw) * ex_global + math.sin(self.yaw) * ey_global
        ye = -math.sin(self.yaw) * ex_global + math.cos(self.yaw) * ey_global
        theta_e = etheta_global

        # 3. Kanayama Control Law
        v_cmd = ref_v * math.cos(theta_e) + self.K_x * xe
        w_cmd = ref_omega + ref_v * (self.K_y * ye + self.K_theta * math.sin(theta_e))

        # 4. Actuator Command
        safe_v = max(self.v, 1.0)
        steer_rad = math.atan((self.wheelbase * w_cmd) / safe_v)
        
        steer_output = -steer_rad 
        steer_output = np.clip(steer_output, -self.max_steer_angle, self.max_steer_angle)
        norm_steer = steer_output / self.max_steer_angle
        
        # P-Control for Speed
        speed_error = v_cmd - self.v
        kp_throttle = 0.8 
        control_val = speed_error * kp_throttle
        
        throttle_output = 0.0; brake_output = 0.0
        if control_val > 0:
            throttle_output = min(control_val, 1.0)
        else:
            brake_output = min(abs(control_val), 1.0)
            
        # 5. Publish
        msg = Vector3Stamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.team_name 
        msg.vector.x = float(throttle_output)
        msg.vector.y = float(norm_steer)
        msg.vector.z = float(brake_output)
        self.control_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    driver = RacingDriver()
    try:
        rclpy.spin(driver)
    except KeyboardInterrupt: pass
    finally:
        driver.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()