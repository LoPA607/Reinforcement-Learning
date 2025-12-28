#!/usr/bin/env python3
import argparse
import numpy as np
import pulp
import sys

def parse_mdp(file_path):
    num_states = num_actions = 0
    gamma = 0.0
    mdptype = ""
    terminal_states = []
    transitions = {}

    with open(file_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            key = parts[0]
            if key == "numStates":
                num_states = int(parts[1])
            elif key == "numActions":
                num_actions = int(parts[1])
            elif key == "end":
                terminal_states = [int(x) for x in parts[1:]] if len(parts) > 1 else []
            elif key == "transition":
                s1, a, s2 = map(int, parts[1:4])
                r = float(parts[4])
                p = float(parts[5])
                transitions.setdefault(s1, {}).setdefault(a, []).append((s2, r, p))
            elif key == "mdptype":
                mdptype = parts[1]
            elif key == "discount":
                gamma = float(parts[1])

    for s in range(num_states):
        transitions.setdefault(s, {})
        for a in range(num_actions):
            transitions[s].setdefault(a, [])
            if not transitions[s][a]:
                transitions[s][a].append((s, 0.0, 1.0))
    return num_states, num_actions, transitions, terminal_states, gamma, mdptype


def evaluate_policy(policy, transitions, num_states, gamma, terminal_states):
    V = np.zeros(num_states)
    for _ in range(1000):
        V_new = np.copy(V)
        delta = 0
        for s in range(num_states):
            if s in terminal_states:
                V_new[s] = 0
                continue
            a = policy[s]
            v_sum = 0
            for (ns, r, p) in transitions[s][a]:
                v_sum += p * (r + gamma * V[ns])
            delta = max(delta, abs(V[s] - v_sum))
            V_new[s] = v_sum
        V = V_new
        if delta < 1e-6:
            break
    return V


def howards_policy_iteration(num_states, num_actions, transitions, gamma, terminal_states):
    policy = np.zeros(num_states, dtype=int)
    for _ in range(100):
        V = evaluate_policy(policy, transitions, num_states, gamma, terminal_states)
        stable = True
        for s in range(num_states):
            if s in terminal_states:
                continue
            q_values = []
            for a in range(num_actions):
                q = 0
                for (ns, r, p) in transitions[s][a]:
                    q += p * (r + gamma * V[ns])
                q_values.append(q)
            best_action = np.argmax(q_values)
            if policy[s] != best_action:
                policy[s] = best_action
                stable = False
        if stable:
            break
    return V, policy


def linear_programming(num_states, num_actions, transitions, gamma, terminal_states):
    prob = pulp.LpProblem("MDP_LP", pulp.LpMinimize)
    V_vars = [pulp.LpVariable(f"V_{s}") for s in range(num_states)]

    for s in terminal_states:
        prob += V_vars[s] == 0

    for s in range(num_states):
        if s in terminal_states:
            continue
        for a in range(num_actions):
            expr = pulp.lpSum(p * (r + gamma * V_vars[s2]) for (s2, r, p) in transitions[s][a])
            prob += V_vars[s] >= expr

    prob += pulp.lpSum(V_vars)
    prob.solve(pulp.PULP_CBC_CMD(msg=0))

    V = np.array([pulp.value(v) for v in V_vars])
    policy = np.zeros(num_states, dtype=int)
    for s in range(num_states):
        q_values = []
        for a in range(num_actions):
            q = sum(p * (r + gamma * V[s2]) for (s2, r, p) in transitions[s][a])
            q_values.append(q)
        policy[s] = np.argmax(q_values)
    return V, policy


def parse_policy(file_path):
    with open(file_path, 'r') as f:
        return np.array([int(line.strip()) for line in f if line.strip()])


def print_output(V, policy):
    for s in range(len(V)):
        print(f"{V[s]:.6f}\t{policy[s]}")


def main():
    parser = argparse.ArgumentParser(description="Simple MDP Planner")
    parser.add_argument("--mdp", required=True, help="Path to MDP file")
    parser.add_argument("--algorithm", choices=["hpi", "lp"], default="lp", help="Choose algorithm")
    parser.add_argument("--policy", help="Policy file for evaluation")
    args = parser.parse_args()

    num_states, num_actions, transitions, terminal_states, gamma, mdptype = parse_mdp(args.mdp)

    if args.policy:
        policy = parse_policy(args.policy)
        V = evaluate_policy(policy, transitions, num_states, gamma, terminal_states)
        print_output(V, policy)
    else:
        if args.algorithm == "hpi":
            V, policy = howards_policy_iteration(num_states, num_actions, transitions, gamma, terminal_states)
        else:
            V, policy = linear_programming(num_states, num_actions, transitions, gamma, terminal_states)
        print_output(V, policy)


if __name__ == "__main__":
    main()
