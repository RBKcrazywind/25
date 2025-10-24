import cv2
import numpy as np
import time
import serial
import re
import statistics
from collections import deque

# ================== 串口初始化 ==================
ser = serial.Serial('COM6', 9600, timeout=1)

# ================== 参数配置 ==================
N = 4                                     # 地图大小
CELL_SIZE = 100                           # 每格像素大小
WALL_COLOR = (0, 0, 255)
CAR_COLOR = (0, 180, 180)
PATH_COLOR = (60, 60, 60)
STEP_DELAY = 3
START = (1, 2)                            # 起点
GOAL = (1,1)                             # 终点
THRESHOLD = 50.0                          # cm 判墙阈值

DIRS = ['N','E','S','W']
DR = [-1,0,1,0]
DC = [0,1,0,-1]

collecting = True   # 🚦 True=允许采集，False=暂停采集

visited = [[False]*N for _ in range(N)]
known_walls = [[{'N':None,'E':None,'S':None,'W':None} for _ in range(N)] for _ in range(N)]

def in_bounds(r,c): return 0<=r<N and 0<=c<N

# ================== 朝向 ==================
current_heading = 3  # 初始朝向（1=N，2=S，3=W，4=E）
code_to_dir = {1:'N', 2:'S', 3:'W', 4:'E'}
dir_to_code = {'N':1,'S':2,'W':3,'E':4}

# ================== 雷达缓冲与滤波 ==================
buffer = {'F': deque(maxlen=5), 'L': deque(maxlen=5), 'R': deque(maxlen=5)}

def parse_value(raw: str):
    match = re.search(r"[-+]?\d*\.?\d+", raw)
    return float(match.group()) if match else None

def read_lidar_line():
    global collecting
    # 🛑 如果采集被暂停，则直接跳过
    if not collecting:
        return None, None

    line = ser.readline().decode('utf-8').strip()
    if not line or ':' not in line:
        return None, None
    try:
        key, val = line.split(':', 1)
        key = key.strip().replace(',', '')
        val = val.strip()
        if key.upper() == 'YAW' or key.upper() == 'B':
            return None, None
        num = parse_value(val)
        if num is not None and key in buffer:
            buffer[key].append(num)
            return key, num
    except Exception as e:
        print(f"解析错误: {e}, 原始数据: {line}")
    return None, None

# ================== 等待凑齐一帧 ==================
def wait_for_full_frame(timeout=3.0):
    ser.reset_input_buffer()
    for d in buffer:
        buffer[d].clear()
    """
    持续读取串口，直到凑齐F/L/R的完整帧或超时。
    返回 {F:xx, L:xx, R:xx} 或 None
    """
    start = time.time()
    while time.time() - start < timeout:
        read_lidar_line()
        frame = get_filtered_frame()
        if frame:
            return frame
    return None

def process_direction_data(values):
    if len(values) < 3:
        return None
    sorted_vals = sorted(values)
    trimmed = sorted_vals[1:-1]
    return statistics.mean(trimmed)

def get_filtered_frame():
    if all(len(buffer[d]) == 5 for d in ['F', 'L', 'R']):
        result = {}
        for d in ['F', 'L', 'R']:
            avg_val = process_direction_data(buffer[d])
            if avg_val is not None:
                result[d] = round(avg_val, 2)
        for d in buffer:
            buffer[d].clear()
        return result
    return None

# ================== 方向映射 ==================
def map_relative_to_absolute_by_code(heading_code):
    if heading_code == 1:  # N
        return 'N','W','E'
    elif heading_code == 2:  # S
        return 'S','E','W'
    elif heading_code == 3:  # W
        return 'W','S','N'
    elif heading_code == 4:  # E
        return 'E','N','S'
    return 'N','W','E'

def opposite_direction(direction):
    return {'N':'S','S':'N','E':'W','W':'E'}[direction]

def set_wall(r, c, d, val):
    known_walls[r][c][d] = val
    i = DIRS.index(d)
    nr, nc = r + DR[i], c + DC[i]
    if in_bounds(nr, nc):
        known_walls[nr][nc][opposite_direction(d)] = val

# ================== 串口控制 ==================
def send_rotation_command(direction_letter):
    global current_heading
    #global collecting
    #collecting = False  # 暂停采集
    if direction_letter == 'N':
        ser.write(b'1')
        time.sleep(5)
        ser.write(b'1')
    elif direction_letter == 'S':
        ser.write(b'2')
        time.sleep(5)
        ser.write(b'2')
    elif direction_letter == 'W':
        ser.write(b'3')
        time.sleep(5)
        ser.write(b'3')
    elif direction_letter == 'E':
        ser.write(b'4')
        time.sleep(5)
        ser.write(b'4')
    else:
        return
    ser.flush()
    #time.sleep(5)
    current_heading = dir_to_code[direction_letter]
    print(f"➡️ 当前朝向已更新为 {direction_letter} ({current_heading})")

def send_forward_command():
    #global collecting
    ser.write(b'7')
    ser.flush()
    print("🚗 前进")
    time.sleep(2.5)
    ser.write(b'0')
    #time.sleep(5)
    #collecting = True  # 恢复采集
    ser.reset_input_buffer()
    for d in buffer:
        buffer[d].clear()

# ================== 主动探测 ==================
def active_probe_direction(r, c, probe_dir):
    global current_heading
    print(f"🧭 未知方向 {probe_dir}，主动探测中...")
    old_heading = current_heading
    send_rotation_command(probe_dir)

    distance = None
    while distance is None:
        key, val = read_lidar_line()
        frame_probe = get_filtered_frame()
        if frame_probe:
            distance = frame_probe['F']
            print(f"📡 探测结果 {probe_dir} = {distance} cm")

    set_wall(r, c, probe_dir, distance < THRESHOLD)
    send_rotation_command(code_to_dir[old_heading])
    current_heading = old_heading

# ================== 画图 ==================
canvas = np.full((N*CELL_SIZE, N*CELL_SIZE, 3), 169, dtype=np.uint8)

def draw_cell(r, c, color):
    x1, y1 = c * CELL_SIZE, r * CELL_SIZE
    x2, y2 = x1 + CELL_SIZE, y1 + CELL_SIZE
    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, -1)

for r in range(N):
    for c in range(N):
        draw_cell(r, c, (169, 169, 169))

draw_cell(START[0], START[1], (168, 230, 207))
draw_cell(GOAL[0], GOAL[1], (181, 218, 255))

def draw_walls(r, c):
    x1, y1 = c * CELL_SIZE, r * CELL_SIZE
    x2, y2 = x1 + CELL_SIZE, y1 + CELL_SIZE
    if known_walls[r][c]['N']:
        cv2.line(canvas, (x1, y1), (x2, y1), WALL_COLOR, 2)
    if known_walls[r][c]['S']:
        cv2.line(canvas, (x1, y2), (x2, y2), WALL_COLOR, 2)
    if known_walls[r][c]['W']:
        cv2.line(canvas, (x1, y1), (x1, y2), WALL_COLOR, 2)
    if known_walls[r][c]['E']:
        cv2.line(canvas, (x2, y1), (x2, y2), WALL_COLOR, 2)

def draw_car(r, c):
    for rr in range(N):
        for cc in range(N):
            draw_cell(rr, cc, (255, 255, 255) if visited[rr][cc] else (169, 169, 169))
            draw_walls(rr, cc)
    draw_cell(START[0], START[1], (168, 230, 207))
    draw_cell(GOAL[0], GOAL[1], (181, 218, 255))
    cx = c * CELL_SIZE + CELL_SIZE // 2
    cy = r * CELL_SIZE + CELL_SIZE // 2
    cv2.circle(canvas, (cx, cy), CELL_SIZE // 4, CAR_COLOR, -1)

def render():
    cv2.imshow("SLAM", canvas)
    cv2.waitKey(1)

# ================== 路径规划 ==================
def can_move(r, c, dir_idx):
    d = DIRS[dir_idx]
    nr, nc = r + DR[dir_idx], c + DC[dir_idx]
    if not in_bounds(nr, nc): return False
    if not visited[r][c] or not visited[nr][nc]: return False
    return (known_walls[r][c][d] is False and
            known_walls[nr][nc][opposite_direction(d)] is False)

def bfs_shortest_path(src, dst):
    from collections import deque
    (sr, sc), (tr, tc) = src, dst
    q = deque([(sr, sc)])
    prev = {(sr, sc): None}
    while q:
        r, c = q.popleft()
        if (r, c) == (tr, tc):
            break
        for i in range(4):
            if can_move(r, c, i):
                nr, nc = r + DR[i], c + DC[i]
                if (nr, nc) not in prev:
                    prev[(nr, nc)] = (r, c)
                    q.append((nr, nc))
    if (tr, tc) not in prev: return None
    path = []
    cur = (tr, tc)
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()
    return path

def dir_between(a, b):
    (r1, c1), (r2, c2) = a, b
    dr, dc = r2 - r1, c2 - c1
    for i in range(4):
        if dr == DR[i] and dc == DC[i]:
            return DIRS[i]
    return None

def follow_path(path):
    if not path or len(path) < 2:
        print("⚠️ 返航路径为空")
        return
    pts = []
    for (r, c) in path:
        cx = c * CELL_SIZE + CELL_SIZE // 2
        cy = r * CELL_SIZE + CELL_SIZE // 2
        pts.append((cx, cy))
    for i in range(len(pts) - 1):
        cv2.line(canvas, pts[i], pts[i+1], PATH_COLOR, 2)
    render()

    for i in range(len(path) - 1):
        cur, nxt = path[i], path[i+1]
        d = dir_between(cur, nxt)
        if d is None:
            print(f"❌ 路径方向异常 {cur} -> {nxt}")
            return
        send_rotation_command(d)
        #time.sleep(3)
        send_forward_command()
        #time.sleep(3)
        r, c = nxt
        draw_car(r, c)
        for j in range(len(pts) - 1):
            cv2.line(canvas, pts[j], pts[j+1], PATH_COLOR, 2)
        render()
        #time.sleep(STEP_DELAY)
    print("✅ 返航完成")


# ================== ACD预处理 ==================
def flush_lidar(n=1):
    """丢弃几条旧样本"""
    for _ in range(n):
        ser.readline()

def acd_reset():
    """ACD措施：清空串口+清空buffer+预热"""
    ser.reset_input_buffer()           # A
    for d in buffer:                   # C
        buffer[d].clear()
    #flush_lidar(1)                     # D

# ================== 新增：可走性判定 & 重新扫描 ==================
def has_open_direction(r, c):
    """当前格子是否存在可走且未访问的方向"""
    for i in range(4):
        d = DIRS[i]
        nr, nc = r + DR[i], c + DC[i]
        if not in_bounds(nr, nc):
            continue
        if known_walls[r][c][d] is False and not visited[nr][nc]:
            return True
    return False

def rescan_until_open(r, c, max_retry=3):
    """
    无路可走时，重复进行一轮雷达扫描与更新（含对左右为0的主动探测），
    直到出现可走方向或达到次数上限。
    返回：True 有路可走；False 依然无路
    """
    retry = 0
    while not has_open_direction(r, c) and retry < max_retry:
        print(f"⚠️ 无路可走，重新扫描... 第 {retry+1}/{max_retry} 次")
        # 采集一帧
        while True:
            key, val = read_lidar_line()
            frame = get_filtered_frame()
            if frame:
                print(f"📡 重新扫描结果 ({r},{c}): {frame}")
                f_abs, l_abs, r_abs = map_relative_to_absolute_by_code(current_heading)
                # 前方可信
                set_wall(r, c, f_abs, frame['F'] < THRESHOLD)
                # 左右为0则主动探测
                if frame['L'] == 0:
                    set_wall(r, c, l_abs, None)
                    active_probe_direction(r, c, l_abs)
                else:
                    set_wall(r, c, l_abs, frame['L'] < THRESHOLD)
                if frame['R'] == 0:
                    set_wall(r, c, r_abs, None)
                    active_probe_direction(r, c, r_abs)
                else:
                    set_wall(r, c, r_abs, frame['R'] < THRESHOLD)
                break
        retry += 1
    return has_open_direction(r, c)

# ================== 探索逻辑 ==================
# ================== 🚘 探索逻辑 ==================
def explore():
    r, c = START
    stack = []
    visited_count = 0
    total = N * N

    # 🌟 起点主动探测
    time.sleep(5)
    frame = wait_for_full_frame(timeout=5.0)
    if frame:
        print(f"🔸 起点初次雷达数据 ({r},{c}): {frame}")
        f_abs, l_abs, r_abs = map_relative_to_absolute_by_code(current_heading)
        set_wall(r, c, f_abs, frame['F'] < THRESHOLD)
        if frame['L'] == 0:
            set_wall(r, c, l_abs, None)
            active_probe_direction(r, c, l_abs)
        else:
            set_wall(r, c, l_abs, frame['L'] < THRESHOLD)
        if frame['R'] == 0:
            set_wall(r, c, r_abs, None)
            active_probe_direction(r, c, r_abs)
        else:
            set_wall(r, c, r_abs, frame['R'] < THRESHOLD)
    else:
        print("⚠️ 起点等待超时，未获取到完整雷达帧")

    # 🚀 正式探索循环
    while visited_count < total:
        #time.sleep(5)
        frame = wait_for_full_frame(timeout=5.0)
        if frame:
            print(f"📡 本轮雷达数据 ({r},{c}): {frame}")
            f_abs, l_abs, r_abs = map_relative_to_absolute_by_code(current_heading)
            set_wall(r, c, f_abs, frame['F'] < THRESHOLD)
            if frame['L'] == 0:
                print("⚠️ 左侧返回0，重新读取雷达帧")
                continue  # 🚨 直接跳过这一轮，重新采集
            else:
                set_wall(r, c, l_abs, frame['L'] < THRESHOLD)

            # 右
            if frame['R'] == 0:
                print("⚠️ 右侧返回0，重新读取雷达帧")
                continue
            else:
                set_wall(r, c, r_abs, frame['R'] < THRESHOLD)
        else:
            print(f"❌ 本轮 ({r},{c}) 超时未获取到雷达数据，跳过这一轮")
            continue

        if not visited[r][c]:
            visited[r][c] = True
            visited_count += 1

        draw_car(r, c)
        render()
        print(f"探索 ({r},{c}) | 已访问 {visited_count}/{total}")

        # 🎯 终点返航
        if (r, c) == GOAL:
            print("🎯 已到达终点！开始返航...")
            path_back = bfs_shortest_path(GOAL, START)
            if path_back is None:
                print("❌ 未找到返航路径")
            else:
                print(f"✅ 返航路径: {path_back}")
                follow_path(path_back)
            break

        # 🚫 无路 → 重新扫描
        if not has_open_direction(r, c):
            print(f"❌ ({r},{c}) 无可行方向，进入重新扫描")
            ok = rescan_until_open(r, c, max_retry=5)
            if not ok:
                print("⚠️ 多次重新扫描后仍无路，尝试回退")

        moved = False
        for i in range(4):
            d = DIRS[i]
            nr, nc = r + DR[i], c + DC[i]
            if not in_bounds(nr, nc):
                continue
            if known_walls[r][c][d] is False and not visited[nr][nc]:
                send_rotation_command(d)
                send_forward_command()
                stack.append((r, c, i))
                r, c = nr, nc
                moved = True
                # ✅ A. 记录来路为可通
                set_wall(r, c, opposite_direction(d), False)
                break

        if moved:
            time.sleep(STEP_DELAY)
            continue

        # ↩️ 回退或兜底掉头
        if stack:
            pr, pc, from_dir = stack.pop()
            back_dir = opposite_direction(DIRS[from_dir])
            send_rotation_command(back_dir)
            send_forward_command()
            r, c = pr, pc
            time.sleep(STEP_DELAY)
        else:
            # ✅ B. 无栈兜底：原地掉头，如果后方无墙则退一格
            back_dir = opposite_direction(code_to_dir[current_heading])
            print(f"🌀 无路 + 无栈，原地掉头至 {back_dir}")
            send_rotation_command(back_dir)
            if known_walls[r][c].get(back_dir) is False:
                i = DIRS.index(back_dir)
                nr, nc = r + DR[i], c + DC[i]
                if in_bounds(nr, nc):
                    send_forward_command()
                    r, c = nr, nc
                    time.sleep(STEP_DELAY)
                    continue
            print("🛑 无安全退路，探索结束")
            break

    print("✅ 探索+返航完成")
    ser.close()
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ================== 主程序 ==================
if __name__ == "__main__":
    explore()
