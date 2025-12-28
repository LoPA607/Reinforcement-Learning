from minichess.chess.fastchess import Chess
from .base_agent import BaseAgent
import random
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

class Task2Agent(BaseAgent):
    def __init__(self, name="Task2Agent"):
        super().__init__(name)
        # Adjusted piece values for 5x4 minichess
        self.piece_values = [10, 30, 30, 50, 90, 1000]
        self.move_count = 0
        
    def evaluate_position(self, chess_obj: Chess, my_color: int):

        result = chess_obj.game_result()
        if result is not None:
            if result == my_color: return 100000
            elif result == (1 - my_color): return -100000
            else: return -20  # Small draw penalty
        
        score = 0
        # 1. MATERIAL (most important)
        for piece_type in range(6):
            my_count = chess_obj.bitboards[my_color, piece_type].bit_count()
            opp_count = chess_obj.bitboards[1 - my_color, piece_type].bit_count()
            score += (my_count - opp_count) * self.piece_values[piece_type]
        
        # 2. AGGRESSIVE PLAY BASED ON COLOR
        opp_king_pos = chess_obj.find_king(1 - my_color)
        my_king_pos = chess_obj.find_king(my_color)
        
        # If playing as Black, be more aggressive
        if my_color == 0:  # Black
            # Extra aggression bonus for Black
            if opp_king_pos:
                # Attack opponent king more aggressively as Black
                attack_bonus = 0
                for piece_type in range(5):  # All pieces except king
                    for bit in self.get_true_bits(chess_obj.bitboards[my_color, piece_type]):
                        pi, pj = self.unflat(bit, chess_obj.dims)
                        dist = abs(pi - opp_king_pos[0]) + abs(pj - opp_king_pos[1])
                        attack_bonus += (6 - dist) * 3  # Bigger bonus for Black
                score += attack_bonus
            
            # Pawn advancement bonus for Black
            pawn_bb = chess_obj.bitboards[my_color, 0]
            for bit in self.get_true_bits(pawn_bb):
                i, j = self.unflat(bit, chess_obj.dims)
                # Black pawns advancing upward (lower i values)
                score += (chess_obj.dims[0] - 1 - i) * 3  # Bigger bonus for Black pawns
        
        else:  # White
            # Standard evaluation for White
            if opp_king_pos:
                attack_bonus = 0
                for piece_type in range(5):
                    for bit in self.get_true_bits(chess_obj.bitboards[my_color, piece_type]):
                        pi, pj = self.unflat(bit, chess_obj.dims)
                        dist = abs(pi - opp_king_pos[0]) + abs(pj - opp_king_pos[1])
                        attack_bonus += (6 - dist) * 2
                score += attack_bonus
            
            # Pawn advancement for White
            pawn_bb = chess_obj.bitboards[my_color, 0]
            for bit in self.get_true_bits(pawn_bb):
                i, j = self.unflat(bit, chess_obj.dims)
                # White pawns advancing downward (higher i values)
                score += i * 2
        
        # 3. MOBILITY (simplified for speed)
        moves, proms = chess_obj.legal_moves()
        my_mobility = len(piece_matrix_to_legal_moves(moves, proms))
        score += my_mobility * 0.5
        
        # 4. KING SAFETY - more important for White, less for aggressive Black
        if my_king_pos:
            if my_color == 1:  # White - prioritize safety
                if self.move_count < 6 and my_king_pos[0] == 2:  # King in center
                    score -= 15
            else:  # Black - less concern for king safety early
                if self.move_count < 4 and my_king_pos[0] == 2:
                    score -= 5
        
        return score

    def move(self, chess_obj: Chess):

        my_color = chess_obj.turn
        self.move_count += 1
        
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        
        if not legal_moves:
            return None
       
        for move in legal_moves:
            chess_copy = chess_obj.copy()
            (i, j), (dx, dy), promo = move
            chess_copy.make_move(i, j, dx, dy, promo)
            if chess_copy.game_result() == my_color:
                return move
        
        # FOR BLACK: More aggressive immediate moves
        if my_color == 0:  # Black
            # Priority: Captures that don't lose material
            good_captures = []
            for move in legal_moves:
                (i, j), (dx, dy), promo = move
                target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
                if target_piece != -1 and target_color != my_color:
                    # Check if capture is good (not losing more valuable piece)
                    my_piece_value = self.piece_values[chess_obj.piece_at(i, j, my_color)]
                    target_piece_value = self.piece_values[target_piece]
                    if target_piece_value >= my_piece_value:  # Good or equal trade
                        good_captures.append(move)
            
            if good_captures:
                # Return the best capture
                best_capture = None
                best_value = -1
                for move in good_captures:
                    (i, j), (dx, dy), promo = move
                    target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
                    if self.piece_values[target_piece] > best_value:
                        best_value = self.piece_values[target_piece]
                        best_capture = move
                if best_capture:
                    return best_capture
        
        # Use minimax with alpha-beta pruning
        best_move = None
        best_value = float('-inf')
        alpha = float('-inf')
        beta = float('inf')
        
        # Order moves aggressively, especially for Black
        ordered_moves = self.aggressive_order_moves(chess_obj, legal_moves, my_color)
        
        # Search depth adjustment based on color
        search_depth = 3 if my_color == 1 else 2  # Deeper for White, shallower but more aggressive for Black
        
        for move in ordered_moves[:10]:  # Check top 10 moves
            chess_copy = chess_obj.copy()
            (i, j), (dx, dy), promo = move
            chess_copy.make_move(i, j, dx, dy, promo)
            
            # Skip immediate losses
            result = chess_copy.game_result()
            if result == (1 - my_color):
                continue
                
            value = self.minimax(chess_copy, search_depth, False, my_color, alpha, beta)
            
            # Extra bonus for aggressive moves as Black
            if my_color == 0:
                target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
                if target_piece != -1 and target_color != my_color:
                    value += self.piece_values[target_piece] * 0.5
                if promo != -1:
                    value += 100
            
            if value > best_value:
                best_value = value
                best_move = move
                
            alpha = max(alpha, best_value)
            if beta <= alpha:
                break
        
        return best_move if best_move else ordered_moves[0]

    def minimax(self, chess_obj: Chess, depth: int, maximizing: bool, my_color: int, alpha: float, beta: float):

        # Terminal node check
        result = chess_obj.game_result()
        if result is not None:
            if result == my_color: return 100000 - depth
            elif result == (1 - my_color): return -100000 + depth
            else: return -20
        
        if depth == 0:
            return self.evaluate_position(chess_obj, my_color)
        
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        
        if not legal_moves:
            return self.evaluate_position(chess_obj, my_color)
        
        if maximizing:
            max_eval = float('-inf')
            ordered_moves = self.aggressive_order_moves(chess_obj, legal_moves, chess_obj.turn)
            for move in ordered_moves[:6]:  # Limit branching
                chess_copy = chess_obj.copy()
                (i, j), (dx, dy), promo = move
                chess_copy.make_move(i, j, dx, dy, promo)
                
                eval = self.minimax(chess_copy, depth-1, False, my_color, alpha, beta)
                max_eval = max(max_eval, eval)
                alpha = max(alpha, eval)
                if beta <= alpha:
                    break
            return max_eval
        else:
            min_eval = float('inf')
            ordered_moves = self.aggressive_order_moves(chess_obj, legal_moves, chess_obj.turn)
            for move in ordered_moves[:6]:  # Limit branching
                chess_copy = chess_obj.copy()
                (i, j), (dx, dy), promo = move
                chess_copy.make_move(i, j, dx, dy, promo)
                
                eval = self.minimax(chess_copy, depth-1, True, my_color, alpha, beta)
                min_eval = min(min_eval, eval)
                beta = min(beta, eval)
                if beta <= alpha:
                    break
            return min_eval

    def aggressive_order_moves(self, chess_obj: Chess, moves, my_color: int):
    
        scored_moves = []
        
        for move in moves:
            (i, j), (dx, dy), promo = move
            score = 0
            
            # Captures - highest priority
            target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
            if target_piece != -1 and target_color != my_color:
                victim_value = self.piece_values[target_piece]
                aggressor_value = self.piece_values[chess_obj.piece_at(i, j, my_color)]
                score += 10000 + victim_value - (aggressor_value * 0.1)  # Favor captures
            
            # Promotions
            if promo != -1:
                score += 8000
            
            # Checks
            if self.quick_gives_check(chess_obj, move, my_color):
                score += 600
            
            # Pawn pushes - more important for aggressive play
            piece_type = chess_obj.piece_at(i, j, my_color)
            if piece_type == 0:  # Pawn
                if my_color == 0:  # Black - bigger bonus
                    score += 100 + (chess_obj.dims[0] - 1 - (i + dx)) * 10
                else:  # White
                    score += 80 + (i + dx) * 8
            
            # Piece development in opening
            if self.move_count < 6:
                if piece_type in [1, 2]:  # Knights and bishops
                    score += 50
                if piece_type == 0:  # Pawns in center
                    if (i + dx, j + dy) in [(2,1), (2,2)]:
                        score += 30
            
            scored_moves.append((score, move))
        
        # Sort by score
        scored_moves.sort(key=lambda x: x[0], reverse=True)
        return [move for _, move in scored_moves]

    def quick_gives_check(self, chess_obj: Chess, move, my_color: int):
     
        (i, j), (dx, dy), promo = move
        opp_king_pos = chess_obj.find_king(1 - my_color)
        
        if not opp_king_pos:
            return False
        
        new_pos = (i + dx, j + dy)
        dist_x = abs(new_pos[0] - opp_king_pos[0])
        dist_y = abs(new_pos[1] - opp_king_pos[1])
        
        piece_type = chess_obj.piece_at(i, j, my_color)
        
        if piece_type == 1:  # Knight
            return (dist_x == 2 and dist_y == 1) or (dist_x == 1 and dist_y == 2)
        elif piece_type in [2, 4]:  # Bishop/Queen diagonal
            return dist_x == dist_y and dist_x > 0
        elif piece_type in [3, 4]:  # Rook/Queen straight
            return (dist_x == 0 and dist_y > 0) or (dist_y == 0 and dist_x > 0)
        elif piece_type == 0:  # Pawn
            return dist_x == 1 and dist_y == 1
        
        return False

    # Helper functions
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