
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import copy
import os
import math

# ==========================================
# [설정 파라미터]
# ==========================================
INPUT_CSV = 'waypoints_final.csv'           
OUTPUT_CSV = 'optimal_waypoints_final_0.9.csv'  
OUTPUT_IMG = 'racing_line_result_result.png' 

ROAD_WIDTH = 7.0          # 도로 전체 폭 [m]
CAR_WIDTH = 1.2           # 차량 폭 [m]
SAFETY_MARGIN = 0.9       # 벽으로부터의 안전 여유 거리 [m]

# [차량 물리 파라미터 추가]
WHEELBASE = 1.023         # 축거 [m]
MAX_STEER_DEG = 20.0      # 최대 조향각 [도]

# 최적화 파라미터
ITERATIONS = 20000        # 반복 횟수
ALPHA = 0.0               # S자 직선화를 위해 0.0 권장 (기존 0.002에서 수정)
BETA = 0.45               # 경로 펴기 가중치 (0.4 ~ 0.45 추천)
TOLERANCE = 1e-6          

def load_waypoints(file_path):
    try:
        df = pd.read_csv(file_path)
        return df[['x', 'y']].values
    except FileNotFoundError:
        print(f"Error: {file_path} 파일을 찾을 수 없습니다.")
        exit()

def save_waypoints(points, file_path):
    df = pd.DataFrame(points, columns=['x', 'y'])
    df.to_csv(file_path, index=False)
    print(f"Saved optimized path to: {file_path}")

def calculate_boundaries(path, road_width):
    n_points = len(path)
    left_bound = []
    right_bound = []
    half_width = road_width / 2.0
    
    for i in range(n_points):
        prev_idx = (i - 1) % n_points
        next_idx = (i + 1) % n_points
        
        dx = path[next_idx][0] - path[prev_idx][0]
        dy = path[next_idx][1] - path[prev_idx][1]
        
        normal_x = -dy
        normal_y = dx
        
        norm = math.hypot(normal_x, normal_y)
        if norm == 0: 
            normal_x, normal_y = 0, 0
        else:
            normal_x /= norm
            normal_y /= norm
            
        lx = path[i][0] + normal_x * half_width
        ly = path[i][1] + normal_y * half_width
        left_bound.append([lx, ly])
        
        rx = path[i][0] - normal_x * half_width
        ry = path[i][1] - normal_y * half_width
        right_bound.append([rx, ry])
        
    return np.array(left_bound), np.array(right_bound)

def optimize_path(path, boundary_dist):
    optimized_path = copy.deepcopy(path)
    n_points = len(path)
    change = 1.0
    
    # [1] 최소 회전 반경 계산 (Bicycle Model)
    # R_min = L / tan(delta_max)
    max_steer_rad = math.radians(MAX_STEER_DEG)
    min_radius = WHEELBASE / math.tan(max_steer_rad)
    
    print(f"Optimizing path with Physics Constraints...")
    print(f" - Max Steer: {MAX_STEER_DEG} deg")
    print(f" - Min Radius: {min_radius:.2f} m")
    
    for itr in range(ITERATIONS):
        if change < TOLERANCE:
            print(f"Converged at iteration {itr}")
            break
            
        max_change = 0.0
        
        for i in range(n_points):
            prev_idx = (i - 1) % n_points
            next_idx = (i + 1) % n_points
            
            orig_point = path[i]
            curr_point = optimized_path[i]
            prev_point = optimized_path[prev_idx]
            next_point = optimized_path[next_idx]
            
            # --- Step 1: Gradient Descent (Smoothing) ---
            new_x = curr_point[0] + ALPHA * (orig_point[0] - curr_point[0]) + \
                    BETA * (prev_point[0] + next_point[0] - 2 * curr_point[0])
            new_y = curr_point[1] + ALPHA * (orig_point[1] - curr_point[1]) + \
                    BETA * (prev_point[1] + next_point[1] - 2 * curr_point[1])
            
            # --- Step 2: Curvature Constraint (Max Steer Limit) ---
            # 현재 점이 앞/뒤 점을 잇는 선분(현)에서 얼마나 떨어져 있는지(Sagitta) 체크
            
            # 앞/뒤 점의 중점 (Midpoint of Chord)
            mid_x = (prev_point[0] + next_point[0]) / 2.0
            mid_y = (prev_point[1] + next_point[1]) / 2.0
            
            # 현의 길이 (Chord Length) 절반
            chord_dx = prev_point[0] - next_point[0]
            chord_dy = prev_point[1] - next_point[1]
            chord_len_sq = chord_dx**2 + chord_dy**2
            chord_half_len = math.sqrt(chord_len_sq) / 2.0
            
            # 허용 가능한 최대 Sagitta (Height of Arc) 계산
            # s = R - sqrt(R^2 - (c/2)^2)
            # 물리적으로 현의 절반 길이가 반경보다 길 수는 없음 (직선인 경우 등 예외처리)
            if min_radius > chord_half_len:
                max_sagitta = min_radius - math.sqrt(min_radius**2 - chord_half_len**2)
            else:
                max_sagitta = min_radius # 매우 예외적인 케이스 (급격한 지그재그)
                
            # 현재 Sagitta (중점에서 새로운 점까지의 거리) 계산
            vec_x = new_x - mid_x
            vec_y = new_y - mid_y
            current_sagitta = math.hypot(vec_x, vec_y)
            
            # 만약 현재 곡률이 허용치보다 크면 (즉, Sagitta가 너무 깊으면)
            if current_sagitta > max_sagitta and current_sagitta > 0:
                # 최대 허용 깊이까지만 이동하도록 제한 (Clamping)
                scale = max_sagitta / current_sagitta
                new_x = mid_x + vec_x * scale
                new_y = mid_y + vec_y * scale

            # --- Step 3: Boundary Constraint (Road Width Limit) ---
            diff_x = new_x - orig_point[0]
            diff_y = new_y - orig_point[1]
            dist = np.hypot(diff_x, diff_y)
            
            if dist > boundary_dist:
                scale = boundary_dist / dist
                new_x = orig_point[0] + diff_x * scale
                new_y = orig_point[1] + diff_y * scale
                
            # 변화량 체크
            max_change = max(max_change, np.hypot(new_x - optimized_path[i][0], 
                                                  new_y - optimized_path[i][1]))
            
            optimized_path[i] = [new_x, new_y]
            
        change = max_change

    return optimized_path

def visualize(orig_path, opt_path, left_bound, right_bound, safe_dist, save_path):
    plt.figure(figsize=(12, 12))
    
    lb_plot = np.vstack([left_bound, left_bound[0]])
    rb_plot = np.vstack([right_bound, right_bound[0]])
    
    plt.plot(lb_plot[:, 0], lb_plot[:, 1], 'k-', linewidth=2, label='Road Boundary')
    plt.plot(rb_plot[:, 0], rb_plot[:, 1], 'k-', linewidth=2)
    plt.plot(orig_path[:, 0], orig_path[:, 1], 'k--', label='Center Line', alpha=0.3)
    
    opt_plot = np.vstack([opt_path, opt_path[0]])
    plt.plot(opt_plot[:, 0], opt_plot[:, 1], 'r-', linewidth=2.5, label='Optimal Racing Line')
    
    plt.title(f"Racing Line Optimization (Steer Limit: {MAX_STEER_DEG} deg)")
    plt.xlabel("X [m]")
    plt.ylabel("Y [m]")
    plt.axis('equal')
    plt.legend(loc='upper right')
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.savefig(save_path, dpi=300)
    print(f"Saved visualization image to: {save_path}")
    plt.show()

def main():
    if not os.path.exists(INPUT_CSV):
        print(f"Error: 현재 폴더에 '{INPUT_CSV}' 파일이 없습니다.")
        return

    # 1. 데이터 로드
    center_line = load_waypoints(INPUT_CSV)
    print(f"Loaded {len(center_line)} waypoints.")

    # 2. 경계선 계산
    left_bound, right_bound = calculate_boundaries(center_line, ROAD_WIDTH)

    # 3. 최적화 제약 조건 계산
    max_deviation = (ROAD_WIDTH / 2.0) - (CAR_WIDTH / 2.0) - SAFETY_MARGIN
    print(f"Max deviation allowed: {max_deviation:.2f} m")

    # 4. 경로 최적화 수행
    optimal_line = optimize_path(center_line, max_deviation)

    # 5. 결과 저장
    save_waypoints(optimal_line, OUTPUT_CSV)

    # 6. 시각화
    visualize(center_line, optimal_line, left_bound, right_bound, max_deviation, OUTPUT_IMG)

if __name__ == "__main__":
    main()