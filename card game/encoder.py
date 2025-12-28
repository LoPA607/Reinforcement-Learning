#!/usr/bin/env python3
import argparse
from collections import defaultdict


def parse_game_config(file_path):
    lines = [line.strip() for line in open(file_path) if line.strip()]
    config_lines = [line for line in lines if line not in ["Configuration:", "Testcase:"]]
    threshold = int(config_lines[0])
    bonus = int(config_lines[1])
    sequence = list(map(int, config_lines[2].split()))
    return threshold, bonus, sequence

def check_special_sequence(hand, sequence):
    nums = sorted([card[0] for card in hand])
    for i in range(len(nums) - len(sequence) + 1):
        if nums[i:i+len(sequence)] == sequence:
            return True
    return False

def generate_all_hands(threshold):
    cards = [(num, suit) for num in range(1, 14) for suit in ['H', 'D']]
    hands = set()
    hands.add(())
    queue = [()]

    while queue:
        hand = queue.pop()
        hand_sum = sum(card[0] for card in hand)
        for card in cards:
            if card not in hand:
                new_hand = tuple(sorted(hand + (card,)))
                if hand_sum + card[0] < threshold and new_hand not in hands:
                    hands.add(new_hand)
                    queue.append(new_hand)
    return sorted(list(hands))


def encode_mdp(threshold, bonus, sequence):
    all_hands = generate_all_hands(threshold)
    terminal_states_names = ["BUST", "STOP"]
    states = all_hands + terminal_states_names
    state_to_idx = {state: i for i, state in enumerate(states)}

    num_states = len(states)
    num_actions = 28
    terminal_states = [state_to_idx[name] for name in terminal_states_names]

    transitions = defaultdict(lambda: defaultdict(list))
    all_cards = [(num, suit) for num in range(1, 14) for suit in ['H', 'D']]

    for idx, state in enumerate(states):
        if state in terminal_states_names:
            for action in range(num_actions):
                transitions[idx][action].append((idx, 0.0, 1.0))
            continue

        hand = state
        hand_sum = sum(card[0] for card in hand)
        remaining_cards = [c for c in all_cards if c not in hand]

        # Action 0: Add
        if remaining_cards:
            prob = 1.0 / len(remaining_cards)
            for card in remaining_cards:
                new_hand = tuple(sorted(hand + (card,)))
                next_state = "BUST" if sum(new_hand) >= threshold else new_hand
                transitions[idx][0].append((state_to_idx[next_state], 0.0, prob))
        else:
            transitions[idx][0].append((idx, 0.0, 1.0))

        # Actions 1-26: Swap
        for action in range(1, 27):
            if action <= 13:
                swap_card = (action, 'H')
            else:
                swap_card = (action - 13, 'D')

            if swap_card in hand and remaining_cards:
                prob = 1.0 / len(remaining_cards)
                for new_card in remaining_cards:
                    new_hand = list(hand)
                    new_hand.remove(swap_card)
                    new_hand.append(new_card)
                    new_hand = tuple(sorted(new_hand))
                    next_state = "BUST" if sum(new_hand) >= threshold else new_hand
                    transitions[idx][action].append((state_to_idx[next_state], 0.0, prob))
            else:
                transitions[idx][action].append((idx, 0.0, 1.0))

        # Action 27: Stop
        reward = hand_sum
        if check_special_sequence(hand, sequence):
            reward += bonus
        transitions[idx][27].append((state_to_idx["STOP"], reward, 1.0))

    return num_states, num_actions, transitions, terminal_states


def main():
    parser = argparse.ArgumentParser(description="Card Game MDP Encoder")
    parser.add_argument("--game_config", required=True, help="Path to game config file")
    args = parser.parse_args()

    threshold, bonus, sequence = parse_game_config(args.game_config)
    num_states, num_actions, transitions, terminal_states = encode_mdp(threshold, bonus, sequence)

    # Output MDP
    print(f"numStates {num_states}")
    print(f"numActions {num_actions}")
    print(f"end {' '.join(map(str, terminal_states))}")
    print("mdptype episodic")
    print("discount 1.0")

    for s in range(num_states):
        for a in range(num_actions):
            for (s2, r, p) in transitions[s][a]:
                print(f"transition {s} {a} {s2} {r} {p}")

if __name__ == "__main__":
    main()
