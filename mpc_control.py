import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from std_msgs.msg import Float32MultiArray
import csv
import math
import numpy as np
import os
import cvxpy as cp # [필수] 최적화 솔버 라이브러리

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
        
        # 로그 설정
        self.log_dir = os.path.expanduser('~/msc_ws/csv/')
        self.log_path = os.path.join(self.log_dir, 'actual_driving_log_final_mpc.csv')
        self.trace_log = [] 
        
        # ==========================================================
        # 2. 차량 제원
        # ==========================================================
        self.dist_center_to_front = 0.5   
        self.wheelbase = 1.023            
        self.max_steer_angle = math.radians(20.0) 
        self.max_speed_ms = 56.0 / 3.6    
        
        # ==========================================================
        # 3. MPC 파라미터 (튜닝 구역)
        # ==========================================================
        self.prediction_horizon = 10  # N
        self.dt = 0.1                 # dt
        
        # Cost Weights (가중치)
        # Q: [x, y, v, yaw]
        self.Q = np.diag([10.0, 30.0, 30.0, 50.0]) 
        # R: [accel, steer]
        self.R = np.diag([0.05, 0.1])
        # Rd: [jerk, steer_rate]
        self.Rd = np.diag([1.0, 30.0]) 

        # 목표 속도 설정
        self.target_speed_straight = 8.0 
        self.target_speed_corner = 5.0
        
        # [NEW] 곡률 기반 감속 파라미터
        self.curvature_threshold = 0.06   # 이 값보다 곡률이 크면 코너로 인식
        self.preview_distance = 15.0      # 전방 몇 미터까지 곡률을 확인할 것인지
        
        # ==========================================================
        # 4. 초기화
        # ==========================================================
        self.last_idx = 0 
        self.is_initialized = False 
        
        self.x = 0.0; self.y = 0.0; self.yaw = 0.0; self.v = 0.0
        
        self.waypoints = self.load_waypoints(self.csv_path)
        
        # [NEW] 웨이포인트별 곡률(Curvature) 미리 계산
        self.wp_curvature = self.calculate_curvature_profile(self.waypoints)
        
        # Waypoint에 Yaw 정보가 없으므로 미리 계산해둠 (Reference 생성용)
        self.wp_yaw = self.calc_waypoint_yaws(self.waypoints)
        
        self.control_pub = self.create_publisher(Vector3Stamped, '/mobile_system_control/control_msg', 10)
        self.subscription = self.create_subscription(Float32MultiArray, '/mobile_system_control/ego_vehicle', self.status_callback, 10)
        
        self.get_logger().info("Racing Driver Started (MPC + Curvature Preview)...")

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

    def calc_waypoint_yaws(self, waypoints):
        """웨이포인트 사이의 각도를 미리 계산"""
        yaws = []
        if len(waypoints) < 2: return np.zeros(len(waypoints))
        
        for i in range(len(waypoints)):
            next_idx = (i + 1) % len(waypoints)
            dx = waypoints[next_idx][0] - waypoints[i][0]
            dy = waypoints[next_idx][1] - waypoints[i][1]
            yaws.append(math.atan2(dy, dx))
        return np.array(yaws)

    def calculate_curvature_profile(self, waypoints):
        """
        [NEW] 전체 웨이포인트의 곡률을 미리 계산하여 배열로 저장
        """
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

    def save_log_to_csv(self):
        if not self.trace_log: return
        try:
            if not os.path.exists(self.log_dir): os.makedirs(self.log_dir)
            with open(self.log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['x', 'y']) 
                writer.writerows(self.trace_log)
            self.get_logger().info(f"Log saved: {self.log_path}")
        except Exception as e:
            self.get_logger().error(f"Save failed: {e}")

    def status_callback(self, msg):
        data = msg.data
        if len(data) < 4: return 
        self.x = float(data[0]); self.y = float(data[1])
        self.yaw = float(data[2]); self.v = float(data[3])
        self.trace_log.append([self.x, self.y])
        self.compute_control()

    def get_linear_model_matrix(self, v, phi, delta):
        A = np.eye(4)
        A[0, 2] = math.cos(phi) * self.dt
        A[0, 3] = -v * math.sin(phi) * self.dt
        A[1, 2] = math.sin(phi) * self.dt
        A[1, 3] = v * math.cos(phi) * self.dt

        B = np.zeros((4, 2))
        B[2, 0] = self.dt
        B[3, 1] = (v / self.wheelbase) * (1.0 / (math.cos(delta)**2)) * self.dt

        return A, B

    def compute_control(self):
        if len(self.waypoints) == 0: return

        # ----------------------------------------------------------
        # 1. Reference Trajectory Generation (Horizon N)
        # ----------------------------------------------------------
        
        # MPC는 후륜 기준이 모델링에 유리함
        dist_rear = self.wheelbase - self.dist_center_to_front
        rx = self.x - dist_rear * math.cos(self.yaw)
        ry = self.y - dist_rear * math.sin(self.yaw)
        
        # Nearest Point Search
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
        # [NEW] Curvature-based Speed Planning (Preview Loop)
        # ----------------------------------------------------------
        check_idx = min_idx
        accumulated_dist = 0.0
        max_curvature_in_preview = 0.0
        search_len = len(self.waypoints)
        
        # 전방 15m(preview_distance) 동안의 곡률 중 최댓값 탐색
        while accumulated_dist < self.preview_distance:
            k = self.wp_curvature[check_idx]
            if k > max_curvature_in_preview:
                max_curvature_in_preview = k
            
            next_idx = (check_idx + 1) % search_len
            dist_step = np.hypot(self.waypoints[next_idx][0] - self.waypoints[check_idx][0],
                                 self.waypoints[next_idx][1] - self.waypoints[check_idx][1])
            accumulated_dist += dist_step
            check_idx = next_idx
            
            if check_idx == min_idx: break
        
        # 목표 속도 결정
        # 코너가 감지되면 MPC Reference 전체의 속도를 낮춰서 미리 감속 유도
        if max_curvature_in_preview > self.curvature_threshold:
            ref_v = self.target_speed_corner
        else:
            ref_v = self.target_speed_straight

        # Future Reference State 추출 (N steps)
        # ref_traj shape: [4, N+1] -> [x, y, v, yaw]
        ref_traj = np.zeros((4, self.prediction_horizon + 1))
        
        for i in range(self.prediction_horizon + 1):
            idx = (min_idx + i) % len(self.waypoints)
            ref_traj[0, i] = self.waypoints[idx][0]
            ref_traj[1, i] = self.waypoints[idx][1]
            
            # [수정됨] Preview Loop에서 결정된 ref_v를 일괄 적용
            # 이렇게 하면 코너가 다가올 때 Horizon 전체가 '감속' 목표를 갖게 되어 미리 브레이크를 밟음
            ref_traj[2, i] = ref_v
                
            ref_traj[3, i] = self.wp_yaw[idx]

        # ----------------------------------------------------------
        # 2. MPC Solver using CVXPY
        # ----------------------------------------------------------
        
        x_var = cp.Variable((4, self.prediction_horizon + 1)) 
        u_var = cp.Variable((2, self.prediction_horizon))     
        
        cost = 0.0
        constraints = []
        
        constraints += [x_var[:, 0] == np.array([rx, ry, self.v, self.yaw])]
        
        v_linear = max(self.v, 1.0)
        A, B = self.get_linear_model_matrix(v_linear, self.yaw, 0.0)
        
        for t in range(self.prediction_horizon):
            # Cost
            cost += cp.quad_form(x_var[:, t+1] - ref_traj[:, t+1], self.Q)
            cost += cp.quad_form(u_var[:, t], self.R)
            if t < self.prediction_horizon - 1:
                cost += cp.quad_form(u_var[:, t+1] - u_var[:, t], self.Rd)
                
            # Dynamics
            constraints += [x_var[:, t+1] == A @ x_var[:, t] + B @ u_var[:, t]]
            
            # Constraints
            constraints += [u_var[0, t] <= 10.0]
            constraints += [u_var[0, t] >= -4.0]
            
            constraints += [u_var[1, t] <= self.max_steer_angle]
            constraints += [u_var[1, t] >= -self.max_steer_angle]
            
            constraints += [x_var[2, t+1] <= self.max_speed_ms]
            constraints += [x_var[2, t+1] >= 0.0]

        prob = cp.Problem(cp.Minimize(cost), constraints)
        
        accel_cmd = -1.0
        steer_cmd = 0.0
        
        try:
            prob.solve(solver=cp.OSQP, verbose=False, max_iter=20000, eps_abs=1e-3, eps_rel=1e-3)
        except Exception:
            try:
                prob.solve(solver=cp.SCS, verbose=False)
            except Exception: pass

        if prob.status == cp.OPTIMAL or prob.status == cp.OPTIMAL_INACCURATE:
            if u_var[0, 0].value is not None:
                accel_cmd = float(u_var[0, 0].value)
                steer_cmd = float(u_var[1, 0].value)
        
        # ----------------------------------------------------------
        # 3. Output Processing
        # ----------------------------------------------------------
        
        # [중요] 좌회전 = 음수(-) 처리
        steer_output = -steer_cmd
        
        steer_norm = steer_output / self.max_steer_angle
        steer_norm = np.clip(steer_norm, -1.0, 1.0)
        
        throttle = 0.0
        brake = 0.0
        
        if accel_cmd > 0:
            throttle = np.clip(accel_cmd, 0.0, 1.0)
            brake = 0.0
        else:
            throttle = 0.0
            brake = np.clip(abs(accel_cmd), 0.0, 1.0)
            
        msg = Vector3Stamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.team_name 
        msg.vector.x = float(throttle)
        msg.vector.y = float(steer_norm)
        msg.vector.z = float(brake)
        self.control_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    driver = RacingDriver()
    try:
        rclpy.spin(driver)
    except KeyboardInterrupt:
        pass
    finally:
        driver.save_log_to_csv()
        driver.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()