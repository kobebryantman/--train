# ← 本脚本演示：如何把 KataGo 的 analysis 引擎当成子进程启动，并发一条查询，拿到 JSON 结果
"""
This is a simple python program that demonstrates how to run KataGo's
analysis engine as a subprocess and send it a query. It queries the
result of playing the 4-4 point on an empty board and prints out
the json response.
"""

import argparse
import json
import subprocess
import time
from threading import Thread
import sgfmill.boards
import sgfmill.ascii_boards
from typing import Tuple, List, Optional, Union, Literal, Any, Dict

Color = Union[Literal["b"],Literal["w"]]
Move = Union[None,Literal["pass"],Tuple[int,int]]

def sgfmill_to_str(move: Move) -> str:
    """把 sgfmill 的 (y,x) 或 'pass' 转成 GTP 坐标，如 D4"""
    if move is None:
        return "pass"
    if move == "pass":
        return "pass"
    (y,x) = move
    return "ABCDEFGHJKLMNOPQRSTUVWXYZ"[x] + str(y+1)      # ← 行号从 1 开始，跳过 I

class KataGo:
    """封装 KataGo analysis 引擎的子进程交互"""
    def __init__(self, katago_path: str, config_path: str, model_path: str, additional_args: List[str] = []):
        self.query_counter = 0                       # ← 自增 ID，方便异步匹配返回
        # 启动子进程：analysis 模式（非 GTP 模式）
        katago = subprocess.Popen(
            [katago_path, "analysis", "-config", config_path, "-model", model_path, *additional_args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.katago = katago
        # ← 单独线程把 stderr 实时打印到控制台，防止缓冲区堵死
        def printforever():
            while katago.poll() is None:
                data = katago.stderr.readline()
                time.sleep(0)
                if data:
                    print("KataGo: ", data.decode(), end="")
            data = katago.stderr.read()
            if data:
                print("KataGo: ", data.decode(), end="")
        self.stderrthread = Thread(target=printforever, daemon=True)
        self.stderrthread.start()

    def close(self):
        """← 用完记得关 stdin，让子进程优雅退出"""
        self.katago.stdin.close()

    # ← 最常用封装：给定初始棋盘 + 后续手数，就能拿到 policy & value
    def query(self, initial_board: sgfmill.boards.Board, moves: List[Tuple[Color,Move]], komi: float, max_visits=None):
        query = {}

        query["id"] = str(self.query_counter)        # ← 查询序号，可异步匹配
        self.query_counter += 1

        query["moves"] = [(color,sgfmill_to_str(move)) for color, move in moves]  # ← 历史手列表
        query["initialStones"] = []
        # ← 把初始摆子（如果有）也写进查询
        for y in range(initial_board.side):
            for x in range(initial_board.side):
                color = initial_board.get(y,x)
                if color:
                    query["initialStones"].append((color,sgfmill_to_str((y,x))))

        query["rules"] = "Chinese"
        query["komi"] = komi
        query["boardXSize"] = initial_board.side
        query["boardYSize"] = initial_board.side
        query["includePolicy"] = True                # ← 必须要 policy 向量
        if max_visits is not None:
            query["maxVisits"] = max_visits          # ← 限制计算量，越小越快
        return self.query_raw(query)

    # ← 底层：把 dict → JSON → 写给 stdin，再读回一行 JSON 响应
    def query_raw(self, query: Dict[str,Any]):
        self.katago.stdin.write((json.dumps(query) + "\n").encode())
        self.katago.stdin.flush()

        line = ""
        while line == "":                            # ← 阻塞读到非空行
            if self.katago.poll():
                time.sleep(1)
                raise Exception("Unexpected katago exit")
            line = self.katago.stdout.readline()
            line = line.decode().strip()
        response = json.loads(line)
        return response


# ← ====== 下面是演示：空棋盘摆黑 4-4，然后查询 ======
if __name__ == "__main__":
    description = """
    Example script showing how to run KataGo analysis engine and query it from python.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("-katago-path", default= r'D:\store\code\Katago\trt\katago.exe', help="Path to katago executable", required=False)
    parser.add_argument("-config-path", default=r'D:\store\code\Katago\trt\analysis_9x9_chinese.cfg', help="Path to KataGo analysis config", required=False)
    parser.add_argument("-model-path", default=r'D:\store\code\Katago\trt\model.bin.gz', help="Path to neural network .bin.gz file", required=False)
    args = vars(parser.parse_args())
    print(args)

    katago = KataGo(args["katago_path"], args["config_path"], args["model_path"])

    board = sgfmill.boards.Board(9)               # ← 19×19 空棋盘
    komi = 6.5
    moves = [("b",(3,3))]                          # ← 黑下 4-4

    # ← 打印棋盘看看
    displayboard = board.copy()
    for color, move in moves:
        if move != "pass":
            row,col = move
            displayboard.play(row,col,color)
    print(sgfmill.ascii_boards.render_board(displayboard))

    print("Query result: ")
    print(katago.query(board, moves, komi))        # ← 拿到 JSON：policy、value、visit 等

    katago.close()