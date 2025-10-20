import time
import numpy as np
from functools import reduce
import torch
from runners.separated.base_runner import Runner


def _t2n(x):
    return x.detach().cpu().numpy()


class V2VRunner(Runner):
    """Runner class to perform training, evaluation. and data collection for SMAC. See parent class for details."""

    def __init__(self, config):
        super(V2VRunner, self).__init__(config)
        self.interval_prrs = []
        self.interval_attack_success_rates = []
    def run(self):
        self.warmup()

        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        train_episode_rewards = [0 for _ in range(self.n_rollout_threads)]

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            done_episodes_rewards = []
            done_episode_prrs = []
            done_episode_attack_success_rates = []

            for step in range(self.episode_length):
                # Sample actions
                values, actions, action_log_probs, rnn_states, rnn_states_critic = self.collect(step)

                # Obser reward and next obs
                obs, share_obs, rewards, dones, infos, _ = self.envs.step(actions)

                dones_env = np.all(dones, axis=1)
                # for i, done in enumerate(dones_env):
                #     if done: # An episode ended in the i-th parallel environment
                #         if infos[i] and 'prr' in infos[i][0]:
                #             self.interval_prrs.append(infos[i][0]['prr'])
                #         if infos[i] and 'attack_success_rate' in infos[i][0]:
                #             self.interval_attack_success_rates.append(infos[i][0]['attack_success_rate'])
                reward_env = np.mean(rewards, axis=1).flatten()
                train_episode_rewards += reward_env
                for t in range(self.n_rollout_threads):
                    if dones_env[t]:
                        done_episodes_rewards.append(train_episode_rewards[t])
                        train_episode_rewards[t] = 0
                        if infos[t] and 'prr' in infos[t][0]:
                            done_episode_prrs.append(infos[t][0]['prr'])
                        if infos[t] and 'attack_success_rate' in infos[t][0]:
                            done_episode_attack_success_rates.append(infos[t][0]['attack_success_rate'])

                data = obs, share_obs, rewards, dones, infos, \
                       values, actions, action_log_probs, \
                       rnn_states, rnn_states_critic

                # insert data into buffer
                self.insert(data)

            # compute return and update network
            self.compute()
            train_infos = self.train()

            # post process
            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads
            # save model
            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save()

            # log information
            if episode % self.log_interval == 0:
                end = time.time()
                print("\n Scenario {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n"
                      .format(self.all_args.env_name,
                              self.algorithm_name,
                              self.experiment_name,
                              episode,
                              episodes,
                              total_num_steps,
                              self.num_env_steps,
                              int(total_num_steps / (end - start))))

                self.log_train(train_infos, total_num_steps)

                if len(done_episodes_rewards) > 0:
                    aver_episode_rewards = np.mean(done_episodes_rewards)
                    aver_episode_prrs = np.mean(done_episode_prrs)
                    aver_episode_attack_success_rates = np.mean(done_episode_attack_success_rates) 
                    print("some episodes done, average rewards: ", aver_episode_rewards)
                    self.writter.add_scalars("train_episode_rewards", {"aver_rewards": aver_episode_rewards},
                                             total_num_steps)
                    self.writter.add_scalars("train_prr", {"aver_rewards": aver_episode_prrs},
                                             total_num_steps)
                    self.writter.add_scalars("train_attack_success_rate", {"aver_rewards": aver_episode_attack_success_rates},
                                             total_num_steps)

            # eval
            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    def warmup(self):
        # reset env
        obs, share_obs, _ = self.envs.reset()
        # replay buffer
        if not self.use_centralized_V:
            share_obs = obs

        for agent_id in range(self.num_agents):
            self.buffer[agent_id].share_obs[0] = share_obs[:, agent_id].copy()
            self.buffer[agent_id].obs[0] = obs[:, agent_id].copy()

    @torch.no_grad()
    def collect(self, step):
        value_collector = []
        action_collector = []
        action_log_prob_collector = []
        rnn_state_collector = []
        rnn_state_critic_collector = []
        for agent_id in range(self.num_agents):
            self.trainer[agent_id].prep_rollout()
            value, action, action_log_prob, rnn_state, rnn_state_critic \
                = self.trainer[agent_id].policy.get_actions(self.buffer[agent_id].share_obs[step],
                                                            self.buffer[agent_id].obs[step],
                                                            self.buffer[agent_id].rnn_states[step],
                                                            self.buffer[agent_id].rnn_states_critic[step],
                                                            self.buffer[agent_id].masks[step])
            value_collector.append(_t2n(value))
            action_collector.append(_t2n(action))
            action_log_prob_collector.append(_t2n(action_log_prob))
            rnn_state_collector.append(_t2n(rnn_state))
            rnn_state_critic_collector.append(_t2n(rnn_state_critic))
        # [self.envs, agents, dim]
        values = np.array(value_collector).transpose(1, 0, 2)
        actions = np.array(action_collector).transpose(1, 0, 2)
        action_log_probs = np.array(action_log_prob_collector).transpose(1, 0, 2)
        rnn_states = np.array(rnn_state_collector).transpose(1, 0, 2, 3)
        rnn_states_critic = np.array(rnn_state_critic_collector).transpose(1, 0, 2, 3)

        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        obs, share_obs, rewards, dones, infos, \
        values, actions, action_log_probs, rnn_states, rnn_states_critic = data

        dones_env = np.all(dones, axis=1)

        rnn_states[dones_env == True] = np.zeros(
            ((dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        rnn_states_critic[dones_env == True] = np.zeros(
            ((dones_env == True).sum(), self.num_agents, *self.buffer[0].rnn_states_critic.shape[2:]), dtype=np.float32)

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        active_masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
        active_masks[dones_env == True] = np.ones(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        if not self.use_centralized_V:
            share_obs = obs

        for agent_id in range(self.num_agents):
            self.buffer[agent_id].insert(share_obs[:, agent_id], obs[:, agent_id], rnn_states[:, agent_id],
                                         rnn_states_critic[:, agent_id], actions[:, agent_id],
                                         action_log_probs[:, agent_id],
                                         values[:, agent_id], rewards[:, agent_id], masks[:, agent_id], None,
                                         active_masks[:, agent_id], None)

    def log_train(self, train_infos, total_num_steps):
        print("average_step_rewards is {}.".format(np.mean(self.buffer[0].rewards)))
        for agent_id in range(self.num_agents):
            train_infos[agent_id]["average_step_rewards"] = np.mean(self.buffer[agent_id].rewards)
            for k, v in train_infos[agent_id].items():
                agent_k = "agent%i/" % agent_id + k
                self.writter.add_scalars(agent_k, {agent_k: v}, total_num_steps)
        # 1. Log metrics for episodes that completed during this interval
        if len(self.interval_prrs) > 0:
            avg_prr = np.mean(self.interval_prrs)
            avg_attack_rate = np.mean(self.interval_attack_success_rates)
            
            print(f"On these episodes: Avg PRR={avg_prr:.3f}, Avg Attack Success Rate={avg_attack_rate:.3f}.")
            
            if self.writter is not None:
                self.writter.add_scalar("Perf/Avg_PRR", avg_prr, total_num_steps)
                self.writter.add_scalar("Perf/Avg_Attack_Success_Rate", avg_attack_rate, total_num_steps)

            # Reset lists for the next logging interval
            self.interval_prrs.clear()
            self.interval_attack_success_rates.clear()

    # -- END NEW --
    # @torch.no_grad()
    # def eval(self, total_num_steps):
    #     eval_episode = 0
    #     eval_episode_rewards = []
    #     one_episode_rewards = []
    #     for eval_i in range(self.n_eval_rollout_threads):
    #         one_episode_rewards.append([])
    #         eval_episode_rewards.append([])

    #     eval_obs, eval_share_obs, _ = self.eval_envs.reset()

    #     eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size),
    #                                dtype=np.float32)
    #     eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

    #     while True:
    #         eval_actions_collector = []
    #         eval_rnn_states_collector = []
    #         for agent_id in range(self.num_agents):
    #             self.trainer[agent_id].prep_rollout()
    #             eval_actions, temp_rnn_state = \
    #                 self.trainer[agent_id].policy.act(eval_obs[:, agent_id],
    #                                                   eval_rnn_states[:, agent_id],
    #                                                   eval_masks[:, agent_id],
    #                                                   deterministic=True)
    #             eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
    #             eval_actions_collector.append(_t2n(eval_actions))

    #         eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

    #         # Obser reward and next obs
    #         eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, _ = self.eval_envs.step(
    #             eval_actions)
    #         for eval_i in range(self.n_eval_rollout_threads):
    #             one_episode_rewards[eval_i].append(eval_rewards[eval_i])

    #         eval_dones_env = np.all(eval_dones, axis=1)

    #         eval_rnn_states[eval_dones_env == True] = np.zeros(
    #             ((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)

    #         eval_masks = np.ones((self.all_args.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
    #         eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, 1),
    #                                                       dtype=np.float32)

    #         for eval_i in range(self.n_eval_rollout_threads):
    #             if eval_dones_env[eval_i]:
    #                 eval_episode += 1
    #                 eval_episode_rewards[eval_i].append(np.sum(one_episode_rewards[eval_i], axis=0))
    #                 one_episode_rewards[eval_i] = []

    #         if eval_episode >= self.all_args.eval_episodes:
    #             eval_episode_rewards = np.concatenate(eval_episode_rewards)
    #             eval_env_infos = {'eval_average_episode_rewards': eval_episode_rewards,
    #                               'eval_max_episode_rewards': [np.max(eval_episode_rewards)]}
    #             self.log_env(eval_env_infos, total_num_steps)
    #             print("eval_average_episode_rewards is {}.".format(np.mean(eval_episode_rewards)))
    #             break
    
    # @torch.no_grad()
    # def eval(self, total_num_steps):
    #     # Import necessary libraries for logging
    #     import json
    #     import os
    #     import datetime

    #     eval_episode = 0
    #     eval_episode_rewards = []
    #     one_episode_rewards = [[] for _ in range(self.n_eval_rollout_threads)]
        
    #     # --- Logging initialization ---
    #     # List to store the 'infos' dictionary from each step of the first episode
    #     all_infos_for_first_episode = [] 
    #     # Flag to ensure we only save the log for the first completed episode in an eval cycle
    #     has_saved_log_for_this_eval = False
    #     # --- End of Logging initialization ---

    #     eval_obs, eval_share_obs, _ = self.eval_envs.reset()

    #     eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size),
    #                                dtype=np.float32)
    #     eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

    #     while True:
    #         eval_actions_collector = []
    #         for agent_id in range(self.num_agents):
    #             self.trainer[agent_id].prep_rollout()
    #             eval_actions, temp_rnn_state = \
    #                 self.trainer[agent_id].policy.act(eval_obs[:, agent_id],
    #                                                   eval_rnn_states[:, agent_id],
    #                                                   eval_masks[:, agent_id],
    #                                                   deterministic=True)
    #             eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
    #             eval_actions_collector.append(_t2n(eval_actions))

    #         eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

    #         eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, _ = self.eval_envs.step(
    #             eval_actions)
            
    #         # --- Logging data collection ---
    #         # We only log the detailed info from the first parallel environment (index 0)
    #         if not has_saved_log_for_this_eval:
    #             all_infos_for_first_episode.append(eval_infos[0])
    #         # --- End of Logging data collection ---

    #         for eval_i in range(self.n_eval_rollout_threads):
    #             one_episode_rewards[eval_i].append(eval_rewards[eval_i])

    #         eval_dones_env = np.all(eval_dones, axis=1)

    #         eval_rnn_states[eval_dones_env == True] = np.zeros(
    #             ((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)

    #         eval_masks = np.ones((self.all_args.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
    #         eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, 1),
    #                                                       dtype=np.float32)

    #         for eval_i in range(self.n_eval_rollout_threads):
    #             if eval_dones_env[eval_i]:
    #                 eval_episode += 1
                    
    #                 # --- Logic to save detailed logs ---
    #                 # Check if this is the first parallel env and if we haven't saved a log yet
    #                 if eval_i == 0 and not has_saved_log_for_this_eval:
    #                     # Define the directory to save detailed logs
    #                     log_save_dir = os.path.join(os.path.dirname(self.save_dir), 'infos')
    #                     os.makedirs(log_save_dir, exist_ok=True)
                        
    #                     # Create a unique filename with a timestamp
    #                     timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    #                     file_name = f'eval_infos_{timestamp}.json'
    #                     file_path = os.path.join(log_save_dir, file_name)

    #                     # Helper to convert numpy types for JSON serialization
    #                     def convert_numpy(obj):
    #                         if isinstance(obj, np.integer):
    #                             return int(obj)
    #                         elif isinstance(obj, np.floating):
    #                             return float(obj)
    #                         elif isinstance(obj, np.ndarray):
    #                             return obj.tolist()
    #                         elif isinstance(obj, set):
    #                             return list(obj)
    #                         return obj
                        
    #                     try:
    #                         with open(file_path, 'w') as f:
    #                             json.dump(all_infos_for_first_episode, f, indent=4, default=convert_numpy)
    #                         print(f"\nDetailed evaluation log saved to {file_path}")
    #                     except Exception as e:
    #                         print(f"\nError saving evaluation log: {e}")
                        
    #                     # Set the flag to true to prevent saving again in this eval cycle
    #                     has_saved_log_for_this_eval = True
    #                 # --- End of saving logic ---

    #                 eval_episode_rewards.append(np.sum(one_episode_rewards[eval_i], axis=0))
    #                 one_episode_rewards[eval_i] = []

    #         if eval_episode >= self.all_args.eval_episodes:
    #             eval_episode_rewards = np.concatenate(eval_episode_rewards)
    #             eval_env_infos = {'eval_average_episode_rewards': np.mean(eval_episode_rewards),
    #                               'eval_max_episode_rewards': np.max(eval_episode_rewards)}
    #             self.log_env(eval_env_infos, total_num_steps)
    #             print("eval_average_episode_rewards is {}.".format(np.mean(eval_episode_rewards)))
    #             break
    @torch.no_grad()
    def eval(self, total_num_steps):
        # Import necessary libraries for logging
        import json
        import os
        import datetime

        # --- MODIFIED: Initialize lists to store final metrics for ALL completed episodes ---
        eval_all_episode_rewards = []
        eval_all_prrs = []
        eval_all_attack_success_rates = []

        eval_episodes_counted = 0

        # --- MODIFIED: Initialize temporary storage for metrics within each parallel episode ---
        one_episode_rewards = [[] for _ in range(self.n_eval_rollout_threads)]
        # These will store step-wise values before being averaged at episode end
        one_episode_prrs = [[] for _ in range(self.n_eval_rollout_threads)]
        one_episode_attack_rates = [[] for _ in range(self.n_eval_rollout_threads)]

        # --- Flag for detailed JSON logging (remains the same) ---
        has_saved_log_for_this_eval = False
        all_infos_for_first_episode = []

        eval_obs, eval_share_obs, _ = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size),
                                   dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)

        while eval_episodes_counted < self.all_args.eval_episodes:
            eval_actions_collector = []
            for agent_id in range(self.num_agents):
                self.trainer[agent_id].prep_rollout()
                eval_actions, temp_rnn_state = \
                    self.trainer[agent_id].policy.act(eval_obs[:, agent_id],
                                                      eval_rnn_states[:, agent_id],
                                                      eval_masks[:, agent_id],
                                                      deterministic=True)
                eval_rnn_states[:, agent_id] = _t2n(temp_rnn_state)
                eval_actions_collector.append(_t2n(eval_actions))

            eval_actions = np.array(eval_actions_collector).transpose(1, 0, 2)

            eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, _ = self.eval_envs.step(
                eval_actions)

            # --- MODIFIED: Collect rewards AND other metrics at each step for each parallel env ---
            for eval_i in range(self.n_eval_rollout_threads):
                one_episode_rewards[eval_i].append(eval_rewards[eval_i])
                # Extract info if available
                if 'prr' in eval_infos[eval_i][0]:
                    one_episode_prrs[eval_i].append(eval_infos[eval_i][0]['prr'])
                if 'attack_success_rate' in eval_infos[eval_i][0]:
                    one_episode_attack_rates[eval_i].append(eval_infos[eval_i][0]['attack_success_rate'])

            # Detailed JSON logging for the first environment (remains the same)
            if not has_saved_log_for_this_eval:
                all_infos_for_first_episode.append(eval_infos[0])

            eval_dones_env = np.all(eval_dones, axis=1)

            eval_rnn_states[eval_dones_env == True] = np.zeros(
                ((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
            eval_masks = np.ones((self.all_args.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, 1),
                                                          dtype=np.float32)

            for eval_i in range(self.n_eval_rollout_threads):
                if eval_dones_env[eval_i]:
                    # Avoid counting more episodes than requested
                    if eval_episodes_counted >= self.all_args.eval_episodes:
                        continue

                    eval_episodes_counted += 1
                    

                    # --- MODIFIED: When an episode ends, calculate and store its final metrics ---
                    eval_all_episode_rewards.append(np.sum(one_episode_rewards[eval_i]))
                    if one_episode_prrs[eval_i]: # Check if list is not empty
                        eval_all_prrs.append(np.mean(one_episode_prrs[eval_i]))
                    if one_episode_attack_rates[eval_i]: # Check if list is not empty
                        eval_all_attack_success_rates.append(np.mean(one_episode_attack_rates[eval_i]))

                    # Reset temporary lists for this parallel environment
                    one_episode_rewards[eval_i] = []
                    one_episode_prrs[eval_i] = []
                    one_episode_attack_rates[eval_i] = []

                    # Detailed JSON logging logic (remains the same)
                    if eval_i == 0 and not has_saved_log_for_this_eval:
                        # (The JSON saving code you provided is kept here, unchanged)
                        log_save_dir = os.path.join(os.path.dirname(self.save_dir), 'infos')
                        os.makedirs(log_save_dir, exist_ok=True)
                        timestamp = datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
                        file_name = f'eval_infos_{timestamp}.json'
                        file_path = os.path.join(log_save_dir, file_name)
                        def convert_numpy(obj):
                            if isinstance(obj, np.integer): return int(obj)
                            elif isinstance(obj, np.floating): return float(obj)
                            elif isinstance(obj, np.ndarray): return obj.tolist()
                            elif isinstance(obj, set): return list(obj)
                            return obj
                        try:
                            with open(file_path, 'w') as f:
                                json.dump(all_infos_for_first_episode, f, indent=4, default=convert_numpy)
                            print(f"\nDetailed evaluation log saved to {file_path}")
                        except Exception as e:
                            print(f"\nError saving evaluation log: {e}")
                        has_saved_log_for_this_eval = True

        # --- MODIFIED: After the loop, calculate overall averages and log to TensorBoard ---
        avg_eval_reward = np.mean(eval_all_episode_rewards) if eval_all_episode_rewards else 0.0
        avg_eval_prr = np.mean(eval_all_prrs) if eval_all_prrs else 0.0
        avg_eval_attack_rate = np.mean(eval_all_attack_success_rates) if eval_all_attack_success_rates else 0.0

        print("\n----------------------- EVALUATION -----------------------")
        print(f"Evaluation over {eval_episodes_counted} episodes:")
        print(f"  Avg Episode Rewards: {avg_eval_reward:.3f}")
        print(f"  Avg PRR: {avg_eval_prr:.3f}")
        print(f"  Avg Attack Success Rate: {avg_eval_attack_rate:.3f}")
        print("----------------------------------------------------------\n")

        # Assuming self.writter is your TensorBoard SummaryWriter
        if self.writter is not None:
            self.writter.add_scalar("Eval/episode_rewards", avg_eval_reward, total_num_steps)
            self.writter.add_scalar("Eval/Avg_PRR", avg_eval_prr, total_num_steps)
            self.writter.add_scalar("Eval/Avg_Attack_Success_Rate", avg_eval_attack_rate, total_num_steps)
