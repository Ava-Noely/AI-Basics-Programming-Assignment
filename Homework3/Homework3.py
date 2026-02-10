import heapq

class FifteenPuzzle:
    """十五数码问题求解器"""

    # 目标状态
    GOAL_STATE = (
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 11, 12),
        (13, 14, 15, 0)
    )

    # 移动方向
    DIRECTIONS = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 上, 下, 左, 右

    def __init__(self):
        self.nodes_generated = 0
        self.nodes_expanded = 0

    # 表示拼图状态的节点类
    class Node:

        def __init__(self, state, parent=None, move=None, g=0):
            """
            state: 4x4元组表示的状态
            parent: 父节点
            move: 从父节点到当前节点的移动方向
            g: 从起始状态到当前状态的实际代价
            """
            self.state = state
            self.parent = parent
            self.move = move
            self.g = g # 路径成本
            self.h = 0 # 启发式估计
            self.f = 0 # 总成本
            self.empty_pos = self.find_empty()

        # 找到空格位置
        def find_empty(self):
            for i in range(4):
                for j in range(4):
                    if self.state[i][j] == 0:
                        return (i, j)
            return None

        def __lt__(self, other):
            """用于优先队列比较"""
            return self.f < other.f

        def __eq__(self, other):
            """比较两个节点是否相等"""
            return self.state == other.state

        def __hash__(self):
            """哈希函数"""
            return hash(self.state)

        def is_goal(self):
            """检查是否为目标状态"""
            return self.state == FifteenPuzzle.GOAL_STATE

        def get_successors(self):
            """生成所有可能的后续状态"""
            successors = []
            row, col = self.empty_pos

            for dr, dc in FifteenPuzzle.DIRECTIONS:
                new_row, new_col = row + dr, col + dc

                if 0 <= new_row < 4 and 0 <= new_col < 4:
                    # 创建新状态
                    new_state = [list(row) for row in self.state] # 复制
                    new_state[row][col], new_state[new_row][new_col] = \
                        new_state[new_row][new_col], new_state[row][col] # 交换

                    # 转换为元组
                    new_state = tuple(tuple(row) for row in new_state)

                    # 确定移动方向
                    if dr == -1:
                        move = '上'
                    elif dr == 1:
                        move = '下'
                    elif dc == -1:
                        move = '左'
                    else:
                        move = '右'

                    successors.append((new_state, move))

            return successors

        def print_state(self):
            """打印当前状态"""
            print("+" + "----+" * 4)
            for i in range(4):
                print("|", end="")
                for j in range(4):
                    if self.state[i][j] == 0:
                        print("    |", end="")
                    else:
                        print(f" {self.state[i][j]:2d} |", end="")
                print("\n+" + "----+" * 4)
            print(f"g={self.g}, h={self.h}, f={self.f}")
            print()

    def manhattan_distance(self, state):
        """计算曼哈顿距离启发式"""
        distance = 0
        for i in range(4):
            for j in range(4):
                value = state[i][j]
                if value != 0:  # 忽略空格
                    target_row = (value - 1) // 4
                    target_col = (value - 1) % 4
                    distance += abs(i - target_row) + abs(j - target_col)
        return distance

    def solve(self, initial_state):
        """
        使用A*算法求解十五数码问题
        :param initial_state: 初始状态，4x4的元组
        :return: (solution_path, statistics) 解决方案路径和统计信息
        """
        self.nodes_generated = 0
        self.nodes_expanded = 0

        # 创建起始节点
        start_node = self.Node(initial_state)
        start_node.h = self.manhattan_distance(initial_state)
        start_node.f = start_node.g + start_node.h
        self.nodes_generated += 1

        # 开放列表（优先队列）32
        open_list = []
        heapq.heappush(open_list, (start_node.f, start_node))

        # 关闭集合（已访问状态）
        closed_set = set()

        # 状态到节点的映射（用于获取最小g值）
        node_dict = {initial_state: start_node}

        while open_list:
            # 获取f值最小的节点
            _, current = heapq.heappop(open_list)

            # 如果已经处理过且g值更大，则跳过
            if current.state in closed_set and node_dict[current.state].g <= current.g:
                continue

            self.nodes_expanded += 1

            # 检查是否为目标状态
            if current.is_goal():

                # 重建路径
                solution_path = []
                node = current
                while node:
                    solution_path.append(node)
                    node = node.parent
                solution_path.reverse()

                # 统计信息
                statistics = {
                    'nodes_generated': self.nodes_generated,
                    'nodes_expanded': self.nodes_expanded,
                    'solution_length': len(solution_path) - 1,
                    'solution_found': True
                }

                return solution_path, statistics

            # 添加到关闭集合
            closed_set.add(current.state)

            # 生成后继状态
            for new_state, move in current.get_successors():
                self.nodes_generated += 1

                # 创建新节点
                new_node = self.Node(new_state, current, move, current.g + 1)
                new_node.h = self.manhattan_distance(new_state)
                new_node.f = new_node.g + new_node.h

                # 如果新状态未访问过，或找到了更短的路径
                if new_state not in node_dict or new_node.g < node_dict[new_state].g:
                    node_dict[new_state] = new_node
                    heapq.heappush(open_list, (new_node.f, new_node))

        # 无解
        statistics = {
            'nodes_generated': self.nodes_generated,
            'nodes_expanded': self.nodes_expanded,
            'solution_length': 0,
            'solution_found': False
        }

        return [], statistics

    def print_solution(self, solution_path):
        """打印解决方案"""
        if not solution_path:
            print("未找到解决方案！")
            return

        print(f"\n{'=' * 50}")
        print(f"找到解决方案！共需要 {len(solution_path) - 1} 步")
        print(f"{'=' * 50}\n")

        for i, node in enumerate(solution_path):
            if i == 0:
                print(f"步骤 {i}: 初始状态")
            else:
                print(f"步骤 {i}: 将空格向{node.move}移动")
            node.print_state()

        print(f"{'=' * 50}")
        print("解决方案完成！")
        print(f"{'=' * 50}")


def main():

    # 测试状态
    medium_state = (
        (1, 2, 3, 4),
        (5, 6, 7, 8),
        (9, 10, 0, 11),
        (13, 14, 15, 12)
    )

    print("\n测试状态:")

    # 显示初始状态
    solver = FifteenPuzzle()
    start_node = solver.Node(medium_state)
    start_node.print_state()

    print("\n使用曼哈顿距离启发式函数:")
    solution_path, stats = solver.solve(medium_state)
    solver.print_solution(solution_path)

if __name__ == "__main__":
    main()