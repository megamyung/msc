import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Vector3Stamped
from std_msgs.msg import Float32MultiArray
import csv
import math
import numpy as np
import os

def normalize_angle(angle):
    """
    각도를 -pi ~ pi 사이로 정규화하는 헬퍼 함수
    """
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle < -math.pi:
        angle += 2.0 * math.pi
    return angle

class RacingDriver(Node):
    def __init__(self):
        super().__init__('racing_driver_node')
        
        # ==========================================================
        # 1. [필수 수정 구역] 팀 이름 및 경로 설정
        # ==========================================================
        self.team_name = "Bolide"  # Team Name
        
        # 홈 디렉토리(~)를 절대 경로로 변환하여 안전하게 로드
        self.csv_path = os.path.expanduser('~/msc_ws/csv/optimal_waypoints_final.csv')
        
        # [로그 설정]
        self.log_dir = os.path.expanduser('~/msc_ws/csv/')
        self.log_path = os.path.join(self.log_dir, 'actual_driving_log_final_stanley.csv')
        self.trace_log = [] 
        
        # ==========================================================
        # 2. 차량 제원 및 물리 파라미터
        # ==========================================================
        self.dist_center_to_front = 0.5   
        self.wheelbase = 1.023            
        
        self.max_steer_angle = math.radians(20.0)
        self.max_speed_ms = 56.0 / 3.6            
        
        # ==========================================================
        # 3. 제어 파라미터 (Tuning Parameters)
        # ==========================================================
        # [Lateral] Stanley
        self.stanley_k = 2.0         
        
        # [Longitudinal] PID
        self.kp_speed = 2.0   
        self.ki_speed = 0.1  
        self.kd_speed = 0.2   
        
        # 목표 속도 프로파일
        self.target_speed_straight = 17.0 
        self.target_speed_corner = 12.0   
        
        # [NEW] 곡률 기반 감속 파라미터
        self.curvature_threshold = 0.06   # 이 값보다 곡률이 크면 코너로 인식 (0.04~0.08 튜닝)
        self.preview_distance = 25.0      # 전방 몇 미터까지 곡률을 확인할 것인지 (약 1.5초 거리)
        
        # ==========================================================
        # 4. 초기화 및 통신 설정
        # ==========================================================
        self.prev_error = 0.0       
        self.accum_error = 0.0      
        self.last_time = self.get_clock().now() 

        # 웨이포인트 탐색용 변수
        self.last_idx = 0 
        self.is_initialized = False 

        # 랩 타임 로직 변수
        self.lap_start_time = self.get_clock().now()
        self.is_lap_completed = False
        self.start_wp_idx = 0 

        # 차량 상태 변수
        self.x = 0.0; self.y = 0.0; self.yaw = 0.0; self.v = 0.0
        
        # 웨이포인트 로드
        self.waypoints = self.load_waypoints(self.csv_path)
        
        # [NEW] 웨이포인트별 곡률(Curvature) 미리 계산
        self.wp_curvature = self.calculate_curvature_profile(self.waypoints)
        
        self.control_pub = self.create_publisher(
            Vector3Stamped, 
            '/mobile_system_control/control_msg', 
            10
        )
        
        self.subscription = self.create_subscription(
            Float32MultiArray,
            '/mobile_system_control/ego_vehicle', 
            self.status_callback,
            10
        )
        
        self.get_logger().info("Racing Driver Started (Stanley + Curvature Preview)...")
        
    def load_waypoints(self, file_path):
        points = []
        try:
            with open(file_path, 'r') as f:
                reader = csv.reader(f)
                next(reader) 
                for row in reader:
                    points.append([float(row[0]), float(row[1])])
            self.get_logger().info(f"Loaded {len(points)} waypoints from {file_path}")
            return np.array(points)
        except Exception as e:
            self.get_logger().error(f"Failed to load waypoints: {e}")
            return np.array([])

    def calculate_curvature_profile(self, waypoints):
        """
        전체 웨이포인트의 곡률을 미리 계산하여 배열로 저장
        Curvature k = |d_theta / ds|
        """
        n_points = len(waypoints)
        curvatures = np.zeros(n_points)
        
        for i in range(n_points):
            prev_idx = (i - 1) % n_points
            next_idx = (i + 1) % n_points
            
            # 이전 점 -> 현재 점 벡터
            dx1 = waypoints[i][0] - waypoints[prev_idx][0]
            dy1 = waypoints[i][1] - waypoints[prev_idx][1]
            yaw1 = math.atan2(dy1, dx1)
            
            # 현재 점 -> 다음 점 벡터
            dx2 = waypoints[next_idx][0] - waypoints[i][0]
            dy2 = waypoints[next_idx][1] - waypoints[i][1]
            yaw2 = math.atan2(dy2, dx2)
            
            # 헤딩 변화량
            diff_yaw = normalize_angle(yaw2 - yaw1)
            
            # 이동 거리 (ds)
            ds = np.hypot(dx2, dy2)
            if ds < 0.001: ds = 0.001
            
            # 곡률 계산
            curvatures[i] = abs(diff_yaw / ds)
            
        return curvatures

    def save_log_to_csv(self):
        if not self.trace_log:
            self.get_logger().warn("No driving data to save.")
            return

        try:
            if not os.path.exists(self.log_dir):
                os.makedirs(self.log_dir)

            with open(self.log_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['x', 'y']) 
                writer.writerows(self.trace_log)
            
            self.get_logger().info(f"Successfully saved driving log to: {self.log_path}")
        except Exception as e:
            self.get_logger().error(f"Failed to save log: {e}")

    def status_callback(self, msg):
        data = msg.data
        if len(data) < 4: return 

        self.x = float(data[0])
        self.y = float(data[1])
        self.yaw = float(data[2])
        self.v = float(data[3])
        
        self.trace_log.append([self.x, self.y])
        self.compute_control()

    def compute_control(self):
        if len(self.waypoints) == 0:
            return

        # ----------------------------------------------------------
        # 1. Hybrid Waypoint Search
        # ----------------------------------------------------------
        fx = self.x + self.dist_center_to_front * math.cos(self.yaw)
        fy = self.y + self.dist_center_to_front * math.sin(self.yaw)
        
        min_dist = float('inf')
        min_idx = 0
        
        # [Case 1] 초기화 전
        if not self.is_initialized:
            dists = np.hypot(self.waypoints[:, 0] - fx, self.waypoints[:, 1] - fy)
            min_idx = np.argmin(dists)
            min_dist = dists[min_idx]
            
            self.last_idx = min_idx
            self.is_initialized = True
            
            self.start_wp_idx = min_idx
            self.lap_start_time = self.get_clock().now()
            self.get_logger().info(f"Initialized Start Point at Index: {self.start_wp_idx}")
            
        # [Case 2] 주행 중
        else:
            search_range = 50 
            search_len = len(self.waypoints)
            min_idx = self.last_idx 
            
            for i in range(search_range):
                curr_idx = (self.last_idx + i) % search_len
                dist = np.hypot(self.waypoints[curr_idx][0] - fx, 
                                self.waypoints[curr_idx][1] - fy)
                if dist < min_dist:
                    min_dist = dist
                    min_idx = curr_idx
            
            # 랩 타임 로직
            if not self.is_lap_completed:
                now = self.get_clock().now()
                elapsed = (now - self.lap_start_time).nanoseconds / 1e9
                
                if elapsed > 10.0:
                    total_wp = len(self.waypoints)
                    finish_wp_idx = (self.start_wp_idx - 15) % total_wp
                    hit_finish_line = (min_idx == finish_wp_idx)
                    curr_rel = (min_idx - self.start_wp_idx) % total_wp
                    prev_rel = (self.last_idx - self.start_wp_idx) % total_wp
                    passed_finish_line = (prev_rel > total_wp * 0.9) and (curr_rel < total_wp * 0.1)

                    if hit_finish_line or passed_finish_line:
                        self.get_logger().info("\n" + "="*40)
                        self.get_logger().info(f" >>> LAP COMPLETED! Time: {elapsed:.4f} sec")
                        self.get_logger().info("="*40 + "\n")
                        self.is_lap_completed = True

            self.last_idx = min_idx 

        # ----------------------------------------------------------
        # [NEW] Curvature-based Speed Planning (Preview)
        # ----------------------------------------------------------
        check_idx = min_idx
        accumulated_dist = 0.0
        max_curvature_in_preview = 0.0
        search_len = len(self.waypoints)
        
        # 전방 15m(preview_distance) 동안의 곡률 중 최댓값 탐색
        while accumulated_dist < self.preview_distance:
            # 곡률 확인
            k = self.wp_curvature[check_idx]
            if k > max_curvature_in_preview:
                max_curvature_in_preview = k
            
            # 다음 점으로 이동하며 거리 누적
            next_idx = (check_idx + 1) % search_len
            dist_step = np.hypot(self.waypoints[next_idx][0] - self.waypoints[check_idx][0],
                                 self.waypoints[next_idx][1] - self.waypoints[check_idx][1])
            accumulated_dist += dist_step
            check_idx = next_idx
            
            # 한 바퀴 다 돌았으면 중단 (안전장치)
            if check_idx == min_idx: break
        
        # 목표 속도 결정
        # 미리 감지된 최대 곡률이 threshold를 넘으면 코너 속도로 설정
        if max_curvature_in_preview > self.curvature_threshold:
            target_speed = self.target_speed_corner
        else:
            target_speed = self.target_speed_straight

        # ----------------------------------------------------------
        # 2. Stanley Method
        # ----------------------------------------------------------
        target_idx = min_idx
        cte = min_dist 
        
        next_idx = (target_idx + 1) % len(self.waypoints)
        map_vec = self.waypoints[next_idx] - self.waypoints[target_idx]
        ego_vec = np.array([fx - self.waypoints[target_idx][0], 
                            fy - self.waypoints[target_idx][1]])
        
        direction = np.sign(map_vec[0] * ego_vec[1] - map_vec[1] * ego_vec[0])
        cte = direction * cte

        path_yaw = math.atan2(map_vec[1], map_vec[0])
        yaw_error = normalize_angle(path_yaw - self.yaw)
        
        safe_v = max(self.v, 1.0) 
        stanley_output_rad = -yaw_error + math.atan2(self.stanley_k * cte, safe_v)
        stanley_output_rad = np.clip(stanley_output_rad, -self.max_steer_angle, self.max_steer_angle)
        steer_output = stanley_output_rad / self.max_steer_angle

        # ----------------------------------------------------------
        # 3. PID Control
        # ----------------------------------------------------------
        
        current_time = self.get_clock().now()
        dt = (current_time - self.last_time).nanoseconds / 1e9 
        self.last_time = current_time
        if dt <= 0: dt = 0.05 

        error = target_speed - self.v
        self.accum_error += error * dt
        self.accum_error = np.clip(self.accum_error, -5.0, 5.0) 
        
        error_rate = (error - self.prev_error) / dt
        self.prev_error = error
        
        pid_output = (self.kp_speed * error) + (self.ki_speed * self.accum_error) + (self.kd_speed * error_rate)
        
        throttle_output = 0.0
        brake_output = 0.0
        
        if pid_output > 0:
            throttle_output = min(pid_output, 1.0)
            brake_output = 0.0
        else:
            throttle_output = 0.0
            brake_output = min(abs(pid_output), 1.0)
            self.accum_error = 0.0 

        # ----------------------------------------------------------
        # 4. Publish
        # ----------------------------------------------------------
        msg = Vector3Stamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.team_name 
        
        msg.vector.x = float(throttle_output)
        msg.vector.y = float(steer_output)
        msg.vector.z = float(brake_output)
        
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