from minichess.chess.fastchess import Chess
from .base_agent import BaseAgent
import random
from minichess.chess.fastchess_utils import piece_matrix_to_legal_moves

class Task1Agent(BaseAgent):
    def __init__(self, name="Task1Agent"):
        super().__init__(name)
        # Piece values optimized for microchess
        self.piece_values = [10, 30, 25, 40, 80, 1000]  # pawn, knight, bishop, rook, queen, king

    def evaluate_position(self, chess_obj: Chess):
        """
        Ultra-fast evaluation for random opponent
        """
        current_turn = chess_obj.turn
        
        # Quick terminal state check
        result = chess_obj.game_result()
        if result is not None:
            if result == current_turn:
                return 10000
            elif result == (1 - current_turn):
                return -10000
            else:
                return 0
        
        score = 0
        
        for piece_type in range(6):
            my_count = chess_obj.bitboards[current_turn, piece_type].bit_count()
            opp_count = chess_obj.bitboards[1 - current_turn, piece_type].bit_count()
            score += (my_count - opp_count) * self.piece_values[piece_type]
        
        return score

    def move(self, chess_obj: Chess):
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        
        if not legal_moves:
            return None
        
        # Immediate win check
        for move in legal_moves:
            chess_copy = chess_obj.copy()
            (i, j), (dx, dy), promo = move
            chess_copy.make_move(i, j, dx, dy, promo)
            if chess_copy.game_result() == chess_obj.turn:
                return move
        
        best_move = None
        best_score = float('-inf')
        
        # Fast move ordering - captures and promotions first
        scored_moves = []
        for move in legal_moves:
            (i, j), (dx, dy), promo = move
            score = 0
            
            # Capture bonus
            target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
            if target_piece != -1 and target_color != chess_obj.turn:
                score += self.piece_values[target_piece] * 2
            
            # Promotion bonus
            if promo != -1:
                score += 300
            
            scored_moves.append((score, move))
        
        # Sort and take top moves for speed
        scored_moves.sort(key=lambda x: x[0], reverse=True)
        top_moves = [move for _, move in scored_moves[:5]]
        
        for move in top_moves:
            chess_copy = chess_obj.copy()
            (i, j), (dx, dy), promo = move
            chess_copy.make_move(i, j, dx, dy, promo)
            
            # Skip obvious blunders
            result = chess_copy.game_result()
            if result == (1 - chess_obj.turn):
                continue
            
            # Quick depth-1 search against random opponent
            score = self.quick_depth1_search(chess_copy)
            
            # Add immediate bonuses
            target_piece, target_color = chess_obj.any_piece_at(i + dx, j + dy)
            if target_piece != -1 and target_color != chess_obj.turn:
                score += self.piece_values[target_piece]
            
            if promo != -1:
                score += 150
            
            if score > best_score:
                best_score = score
                best_move = move
        
        return best_move if best_move else random.choice(legal_moves)

    def quick_depth1_search(self, chess_obj: Chess):
        moves, proms = chess_obj.legal_moves()
        legal_moves = piece_matrix_to_legal_moves(moves, proms)
        
        if not legal_moves:
            return -10000
        
        # Against random opponent, use average of top 3 responses
        total_score = 0
        sample_size = min(3, len(legal_moves))
        
        for _ in range(sample_size):
            move = random.choice(legal_moves)
            chess_copy = chess_obj.copy()
            (i, j), (dx, dy), promo = move
            chess_copy.make_move(i, j, dx, dy, promo)
            total_score += self.evaluate_position(chess_copy)
        
        return total_score / sample_size

    def reset(self):
        pass