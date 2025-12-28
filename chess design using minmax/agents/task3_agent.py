from minichess.chess.fastchess import Chess
from .base_agent import BaseAgent
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves
import random

class Task3Agent(BaseAgent):
    def __init__(self, name="Task3Agent"):
        super().__init__(name)
        # Different piece values for different colors
        self.piece_values_white = [10, 30, 30, 50, 90, 1000]  # Standard values for White
        self.piece_values_black = [15, 35, 25, 45, 95, 1000]  # Slightly different for Black
        self.move_count = 0
    
    def get_piece_values(self, my_color):
        """Get piece values based on color"""
        return self.piece_values_black if my_color == 0 else self.piece_values_white

  
    def evaluate_position(self, chess_obj: Chess, my_color: int):
        result = chess_obj.game_result()
        if result is not None:
            # CRITICAL FIX: game_result() returns 1=White wins, -1=Black wins, 0=draw
            # my_color: 0=Black, 1=White
            if (result == 1 and my_color == 1) or (result == -1 and my_color == 0):
                return 100000  # I win
            elif (result == 1 and my_color == 0) or (result == -1 and my_color == 1):
                return -100000  # I lose
            else: 
                # MASSIVE draw penalty for Black to force wins
                return -200 if my_color == 0 else -20

        score = 0
        piece_values = self.get_piece_values(my_color)

        # 1. Material
        for piece_type in range(6):
            my_count = chess_obj.bitboards[my_color, piece_type].bit_count()
            opp_count = chess_obj.bitboards[1 - my_color, piece_type].bit_count()
            score += (my_count - opp_count) * piece_values[piece_type]

        # 2. Center control
        center_squares = [(2,1), (2,2), (1,1), (1,2)]
        for (ci, cj) in center_squares:
            piece, color = chess_obj.any_piece_at(ci, cj)
            if color == my_color and piece != -1:
                score += 5
            elif color == (1 - my_color) and piece != -1:
                score -= 5

        # 3. Piece development (early game)
        if self.move_count < 6:
            dev_bonus = 0
            for piece_type in [1, 2, 3, 4]:
                dev_bonus += chess_obj.bitboards[my_color, piece_type].bit_count() * 2
            score += dev_bonus

        # 4. Pawn advancement - SUPER AGGRESSIVE FOR BLACK
        pawn_bb = chess_obj.bitboards[my_color, 0]
        for bit in self.get_true_bits(pawn_bb):
            i, j = self.unflat(bit, chess_obj.dims)
            if my_color == 0:  
                advancement = chess_obj.dims[0] - 1 - i
                score += advancement * 8  
                if advancement >= 3: 
                    score += 25
            else:  # White
                score += i * 2

        # 5. Aggressive attack weighting - COLOR SPECIFIC
        opp_king_pos = chess_obj.find_king(1 - my_color)
        if opp_king_pos:
            attack_bonus = 0
            for piece_type in range(5):
                for bit in self.get_true_bits(chess_obj.bitboards[my_color, piece_type]):
                    pi, pj = self.unflat(bit, chess_obj.dims)
                    dist = abs(pi - opp_king_pos[0]) + abs(pj - opp_king_pos[1])
                    if my_color == 0:  # Black - SUPER AGGRESSIVE
                        attack_bonus += (6 - dist) * 5  # Much higher bonus
                    else:  # White - Balanced
                        attack_bonus += (6 - dist) * 2
            score += attack_bonus

        # 6. Piece safety penalty
        attacked_squares = chess_obj.get_attacked_squares(1 - my_color)
        for piece_type in range(5):
            for bit in self.get_true_bits(chess_obj.bitboards[my_color, piece_type]):
                i, j = self.unflat(bit, chess_obj.dims)
                flat_index = i * chess_obj.dims[1] + j
                try:
                    if (int(attacked_squares) >> flat_index) & 1:
                        score -= piece_values[piece_type] * 0.3
                except:
                    pass

        # 7. Mobility bonus
        moves, proms = chess_obj.legal_moves()
        score += len(piece_matrix_to_legal_moves(moves, proms)) * 0.5

        # 8. King safety
        my_king_pos = chess_obj.find_king(my_color)
        if my_king_pos:
            if my_color == 1 and self.move_count < 6 and my_king_pos[0] == 2:
                score -= 15
            elif my_color == 0 and self.move_count < 4 and my_king_pos[0] == 2:
                score -= 5

        return score

  
    def move(self, chess_obj: Chess):
        my_color = chess_obj.turn
        self.move_count += 1
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        if not legal_moves:
            return None

        # 1. Checkmate in one - FIXED GAME RESULT LOGIC
        for move in legal_moves:
            chess_copy = chess_obj.copy()
            (i, j), (dx, dy), promo = move
            chess_copy.make_move(i, j, dx, dy, promo)
            result = chess_copy.game_result()
            # CRITICAL FIX: Check win condition properly
            if (result == 1 and my_color == 1) or (result == -1 and my_color == 0):
                with open("agent_moves.txt", "a") as f:
                    f.write(f"Move {self.move_count}: {move} (color={my_color})\n")
                return move

        # 2. Best captures for Black (early)
        if my_color == 0:
            all_captures = []
            for move in legal_moves:
                (i, j), (dx, dy), promo = move
                target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
                if target_piece != -1 and target_color != my_color:
                    my_piece_value = self.get_piece_values(my_color)[chess_obj.piece_at(i, j, my_color)]
                    target_piece_value = self.get_piece_values(my_color)[target_piece]
                    if target_piece_value >= my_piece_value * 0.7:
                        all_captures.append((target_piece_value, move))
            if all_captures:
                all_captures.sort(reverse=True)
                chosen_move = all_captures[0][1]
                with open("agent_moves.txt", "a") as f:
                    f.write(f"Move {self.move_count}: {chosen_move} (color={my_color})\n")
                return chosen_move

        # 3. Minimax with alpha-beta
        alpha, beta = float('-inf'), float('inf')
        best_value = float('-inf')
        best_move = None

        ordered_moves = self.aggressive_order_moves(chess_obj, legal_moves, my_color)

        if my_color == 0:
            search_depth = 4 if self.move_count < 8 else 3
        else:
            search_depth = 4

        for move in ordered_moves[:20]:
            chess_copy = chess_obj.copy()
            (i, j), (dx, dy), promo = move
            chess_copy.make_move(i, j, dx, dy, promo)
            result = chess_copy.game_result()
            if result == (1 - my_color):
                continue
            value = self.minimax(chess_copy, search_depth, False, my_color, alpha, beta)
            if self.quick_gives_check(chess_copy, move, my_color):
                value += 300
            if my_color == 0:
                target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
                if target_piece != -1 and target_color != my_color:
                    value += self.get_piece_values(my_color)[target_piece] * 0.5
            if value > best_value:
                best_value = value
                best_move = move
            alpha = max(alpha, best_value)
            if beta <= alpha:
                break

        chosen_move = best_move if best_move else ordered_moves[0]
        with open("agent_moves.txt", "a") as f:
            f.write(f"Move {self.move_count}: {chosen_move} (color={my_color})\n")
        return chosen_move

    
    def minimax(self, chess_obj, depth, maximizing, my_color, alpha, beta):
        result = chess_obj.game_result()
        if result is not None:
            # CRITICAL FIX: Check win condition properly
            if (result == 1 and my_color == 1) or (result == -1 and my_color == 0):
                return 100000 - depth  # I win
            elif (result == 1 and my_color == 0) or (result == -1 and my_color == 1):
                return -100000 + depth  # I lose
            else: 
                return -20  # Draw
        if depth == 0:
            return self.evaluate_position(chess_obj, my_color)
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        if not legal_moves:
            return self.evaluate_position(chess_obj, my_color)

        if maximizing:
            max_eval = float('-inf')
            ordered_moves = self.aggressive_order_moves(chess_obj, legal_moves, chess_obj.turn)
            for move in ordered_moves[:6]:
                chess_copy = chess_obj.copy()
                (i, j), (dx, dy), promo = move
                chess_copy.make_move(i, j, dx, dy, promo)
                eval = self.minimax(chess_copy, depth - 1, False, my_color, alpha, beta)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            ordered_moves = self.aggressive_order_moves(chess_obj, legal_moves, chess_obj.turn)
            for move in ordered_moves[:6]:
                chess_copy = chess_obj.copy()
                (i, j), (dx, dy), promo = move
                chess_copy.make_move(i, j, dx, dy, promo)
                eval = self.minimax(chess_copy, depth - 1, True, my_color, alpha, beta)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    def aggressive_order_moves(self, chess_obj, moves, my_color):
        scored_moves = []
        attacked_squares = chess_obj.get_attacked_squares(1 - my_color)
        piece_values = self.get_piece_values(my_color)
        
        for move in moves:
            (i, j), (dx, dy), promo = move
            score = 0
            target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
            if target_piece != -1 and target_color != my_color:
                score += 10000 + piece_values[target_piece]
            if promo != -1:
                score += 8000
            if self.quick_gives_check(chess_obj, move, my_color):
                score += 1000 if my_color == 0 else 600
            piece_type = chess_obj.piece_at(i, j, my_color)
            if piece_type == 0:
                if my_color == 0:
                    advancement = chess_obj.dims[0] - 1 - (i + dx)
                    score += 150 + advancement * 25
                else:
                    score += 80 + (i + dx) * 8
            target_flat = (i + dx) * chess_obj.dims[1] + (j + dy)
            try:
                if (int(attacked_squares) >> target_flat) & 1:
                    score -= 150
            except:
                pass
            scored_moves.append((score, move))
        scored_moves.sort(key=lambda x: x[0], reverse=True)
        return [m for _, m in scored_moves]

    def quick_gives_check(self, chess_obj, move, my_color):
        (i, j), (dx, dy), promo = move
        opp_king_pos = chess_obj.find_king(1 - my_color)
        if not opp_king_pos:
            return False
        new_pos = (i + dx, j + dy)
        dist_x = abs(new_pos[0] - opp_king_pos[0])
        dist_y = abs(new_pos[1] - opp_king_pos[1])
        piece_type = chess_obj.piece_at(i, j, my_color)
        if piece_type == 1:
            return (dist_x == 2 and dist_y == 1) or (dist_x == 1 and dist_y == 2)
        elif piece_type in [2, 4]:
            return dist_x == dist_y and dist_x > 0
        elif piece_type in [3, 4]:
            return (dist_x == 0 and dist_y > 0) or (dist_y == 0 and dist_x > 0)
        elif piece_type == 0:
            return dist_x == 1 and dist_y == 1
        return False

    def get_true_bits(self, num):
        bits = []
        n = int(num)
        while n:
            b = n & -n
            bits.append(b.bit_length() - 1)
            n -= b
        return bits

    def unflat(self, bit, dims):
        return bit // dims[1], bit % dims[1]

    def reset(self):
        self.move_count = 0
