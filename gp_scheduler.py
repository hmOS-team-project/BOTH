from env.scheduling_env import SchedulingEnv
from context_encoder import HetGATNetwork
import numpy as np
import random
import torch

class GPScheduler():
    """
    Gaussian Process based Scheduler
    """
    def __init__(self, env: SchedulingEnv, device = torch.device("cuda")):
        self.device = device
        self.model = HetGATNetwork(device=device).to(self.device)
        self.env = env

    # Function to check if the sorting satisfies the 'wait' (precedence) constraints
    def is_valid_sort(self, sorting, wait):
        for pair in wait:
            after_task, before_task, _ = pair
            before_task_idx = np.where(sorting == before_task)[0]
            after_task_idx = np.where(sorting == after_task)[0]
            if before_task_idx > after_task_idx:
                return False
        return True

    # Define the initial sorting function
    def custom_sort(self, arr, priority_tasks, order_constraints):
        # Sort tasks with the highest priority first
        sorted_arr = sorted(arr, key=lambda x: priority_tasks.index(x) if x in priority_tasks else float('inf'))

        # Handle precedence constraints
        for constraint in order_constraints:
            task_after, task_before, _ = constraint
            if task_before in sorted_arr and task_after in sorted_arr:
                index_before = sorted_arr.index(task_before)
                index_after = sorted_arr.index(task_after)
                if index_before > index_after:
                    # Swap the positions of the tasks to ensure the constraint is satisfied
                    sorted_arr[index_before], sorted_arr[index_after] = sorted_arr[index_after], sorted_arr[
                        index_before]

        return np.array(sorted_arr)

    def find_valid_task_orders(self, unscheduled_tasks, ddl_list, wait):
        # Generate 100 sorted arrays
        num_samples = 100

        # Use the sorted function to sort by deadline
        sorted_deadline_tasks = sorted(ddl_list, key=lambda x: x[1])
        # Extract the sorted task list
        sorted_task_ids = [task[0] for task in sorted_deadline_tasks]

        sorted_arrays = []
        for _ in range(num_samples):
            np.random.shuffle(unscheduled_tasks)
            sorted_array = self.custom_sort(unscheduled_tasks, sorted_task_ids, wait)
            sorted_arrays.append(sorted_array)

        return sorted_arrays

        # # Generate 100 different sorting results
        # valid_sortings = []
        # while len(valid_sortings) < 100:
        #     random.shuffle(unscheduled_tasks)
        #     if self.is_valid_sort(unscheduled_tasks, wait):
        #         valid_sortings.append(unscheduled_tasks.copy())
        # return valid_sortings

    def generate_worker_order(self, num_workers, num_tasks, num_samples=30):
        worker_order = np.empty((num_samples, num_tasks), dtype=int)

        for i in range(num_samples):
            # Randomly select num_tasks elements from worker_id to form an array of length num_tasks
            order = random.choices(range(num_workers), k=num_tasks)
            # Place this array in the i-th row of worker_order
            worker_order[i, :] = order
        return worker_order


    def generate_action(self):
        """ 
        In order to reduce the size of the action search space as much as possible, first filter the task orders according to the 'wait' (precedence) and 'deadline' constraints, then obtain a set of task orders that satisfy these constraints.
        This helps to avoid generating invalid or low-quality scheduling sequences.
        """
        # env.reset()  # Reset Single Round Scheduler
        _, _, unscheduled_tasks = self.model.get_variables(self.env)

        num_workers = self.env.team.num_robots + self.env.team.num_humans
        num_tasks = self.env.problem.num_tasks

        valid_task_orders = self.find_valid_task_orders(unscheduled_tasks, self.env.problem.ddl, self.env.problem.wait)
        worker_order = self.generate_worker_order(num_workers, num_tasks, num_samples=30)

        # Only return the first 30 sorted orders (if available)
        if len(valid_task_orders) >= 30:
            return np.array(valid_task_orders[:30]), worker_order
        else:
            return np.array(valid_task_orders), worker_order

    # Define Mean Pooling function
    def mean_pooling(self, x):
        return torch.mean(x, dim=0)

    def generate_context(self, checkpoint_folder):
        # Generate a schedule
        g, feat_dict, _ = self.model.get_variables(self.env)
        
        # Get the output embeddings from the GNN
        self.model.load_checkpoint(checkpoint_folder)
        raw_outputs = self.model.gnn(g, feat_dict)

        # Apply Mean Pooling to each output in the dictionary
        task_output = self.mean_pooling(raw_outputs['task']).detach().numpy() + np.random.normal(0, 0.2, 64)
        worker_output = self.mean_pooling(raw_outputs['worker']).detach().numpy() + np.random.normal(0, 0.2, 64)
        state_output = self.mean_pooling(raw_outputs['state']).detach().numpy() + np.random.normal(0, 0.3, 64)

        # # Convert each tensor corresponding to a key into a one-dimensional NumPy array
        # task_array = raw_outputs['task'].view(-1).detach().numpy()
        # worker_array = raw_outputs['worker'].view(-1).detach().numpy()
        # state_array = raw_outputs['state'].view(-1).detach().numpy()
        # Create a new output dictionary
        # new_output = {'task': task_array, 'worker': worker_array, 'state': state_array}
        new_output = {'task': task_output, 'worker': worker_output, 'state': state_output}

        return new_output