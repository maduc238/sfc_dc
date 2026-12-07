"""Offline demand forecasting for the A-MODCD placement baseline."""

from collections import defaultdict, deque
from copy import deepcopy
import random
import time

import networkx as nx

from virne.distributed.config import validate_amodcd_seeds
from virne.distributed.model import Request, VNF, demand_factors, generate_requests


HORIZON = 3


class DemandForecaster:
    """Learn the next three offers from independent synthetic traces on the CPU."""

    def __init__(self, config, graph):
        validate_amodcd_seeds(config, [config['experiment']['seed']])
        try:
            import torch
        except (ImportError, OSError) as error:
            raise ValueError(f'A-MODCD requires a working PyTorch installation on CPU: {error}') from error

        self.torch = torch
        settings, work = config['amodcd'], config['workload']
        self.context = settings['history_requests']
        self.min_vnfs, self.max_vnfs = work['vnfs_per_request']
        self.length_classes = self.max_vnfs - self.min_vnfs + 1
        self.return_to_ingress = work['return_to_ingress']
        self.processing_delay_ms = work['processing_delay_ms']
        self.features = 3 * self.max_vnfs + int(self.return_to_ingress)
        light, heavy = demand_factors(work)
        keys = ('cpu', 'memory_gb', 'bandwidth_mbps')
        self.minimum = [work[key][0] * light for key in keys]
        self.scale = [work[key][1] * heavy for key in keys]
        self.gateways = {dc['id']: f"wan/{dc['wan_node']}" for dc in config['topology']['data_centers']}
        routers = sorted(set(self.gateways.values()))
        self.region = {}
        for node in work['ingress_nodes']:
            ingress = f'wan/{node}'
            distances = nx.single_source_dijkstra_path_length(graph, ingress, weight='latency_ms')
            self.region[ingress] = min(routers, key=lambda router: (distances[router], router != ingress, router))

        started = time.perf_counter()
        seed = settings['training_seed']
        calibration = deepcopy(config)
        calibration['workload']['duration_hours'] = settings['calibration_hours']
        calibration['experiment']['seed'] = seed
        train_trace, grouped = self._trace(calibration)
        calibration['experiment']['seed'] = seed + 1
        valid_trace, valid_groups = self._trace(calibration)
        train = self._windows(train_trace, grouped, seed, 'training')
        validation = self._windows(valid_trace, valid_groups, seed + 1, 'validation')
        self.history = {
            router: deque((features for _, features in
                           (grouped[router] if len(grouped[router]) >= self.context else train_trace)[-self.context:]),
                          maxlen=self.context)
            for router in routers
        }

        # The random stream used by the simulator and other PyTorch callers stays independent.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed % (1 << 63))
            nn = torch.nn
            width = 32
            self.position = nn.Parameter(torch.randn(self.context, width, device='cpu') * 0.02)
            self.model = nn.Sequential(
                nn.Linear(self.features, width, device='cpu'),
                nn.TransformerEncoder(
                    nn.TransformerEncoderLayer(width, nhead=4, dim_feedforward=64, dropout=0.0,
                                               batch_first=True, device='cpu'),
                    num_layers=2, enable_nested_tensor=False),
                nn.Linear(self.context * width, HORIZON * (self.length_classes + self.features), device='cpu'),
            )
            optimizer = torch.optim.Adam([*self.model.parameters(), self.position], lr=0.002)
            inputs, lengths, targets = train
            for _ in range(settings['epochs']):
                for batch in torch.randperm(len(inputs), device='cpu').split(64):
                    logits, demands = self._predict(inputs[batch])
                    expected = targets[batch]
                    mask = expected > 0
                    loss = (nn.functional.cross_entropy(logits.flatten(0, 1), lengths[batch].flatten())
                            + nn.functional.mse_loss(demands[mask], expected[mask]))
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

        self.model.eval()
        self.stats = {
            'amodcd_training_windows': len(train[0]),
            'amodcd_validation_windows': len(validation[0]),
            'amodcd_training_ms': (time.perf_counter() - started) * 1000,
        }
        with torch.inference_mode():
            inputs, lengths, targets = validation
            logits, demands = self._predict(inputs)
            self.stats.update(
                amodcd_validation_length_accuracy=(logits.argmax(dim=-1) == lengths).float().mean().item(),
                amodcd_validation_demand_mae=(demands - targets).abs()[targets > 0].mean().item(),
            )

    def _encode(self, request):
        features = [0.0] * self.features
        for index, vnf in enumerate(request.vnfs):
            features[3 * index:3 * index + 3] = [
                vnf.cpu / self.scale[0], vnf.memory_gb / self.scale[1],
                request.bandwidths[index] / self.scale[2],
            ]
        if self.return_to_ingress:
            features[-1] = request.bandwidths[-1] / self.scale[2]
        return len(request.vnfs) - self.min_vnfs, features

    def _trace(self, config):
        trace, grouped = [], defaultdict(list)
        for request in generate_requests(config):
            item = self._encode(request)
            trace.append(item)
            grouped[self.region[request.ingress]].append(item)
        return trace, grouped

    def _windows(self, trace, grouped, seed, label):
        size = self.context + HORIZON
        sequences = [items for items in grouped.values() if len(items) >= size]
        if not sequences:
            sequences = [trace]
        windows = [(items, end) for items in sequences for end in range(self.context, len(items) - HORIZON + 1)]
        if not windows:
            raise ValueError(f'A-MODCD needs at least {size} offers in the {label} trace. '
                             'Increase amodcd.calibration_hours.')
        if len(windows) > 1024:
            windows = random.Random(seed).sample(windows, 1024)
        inputs, lengths, demands = [], [], []
        for items, end in windows:
            inputs.append([features for _, features in items[end - self.context:end]])
            target = items[end:end + HORIZON]
            lengths.append([length for length, _ in target])
            demands.append([features for _, features in target])
        return tuple(self.torch.tensor(data, device='cpu', dtype=dtype) for data, dtype in
                     ((inputs, self.torch.float32), (lengths, self.torch.long), (demands, self.torch.float32)))

    def _predict(self, inputs):
        encoded = self.model[0](inputs) + self.position
        hidden = self.model[1](encoded).flatten(1)
        output = self.model[2](hidden).reshape(len(inputs), HORIZON, -1)
        return output[..., :self.length_classes], output[..., self.length_classes:].sigmoid()

    def observe_arrival(self, request):
        _, features = self._encode(request)
        self.history[self.region[request.ingress]].append(features)

    def predict(self):
        """Build probe requests from the histories of offers seen so far."""
        routers = list(self.history)
        with self.torch.inference_mode():
            inputs = self.torch.tensor([list(self.history[r]) for r in routers],
                                       dtype=self.torch.float32, device='cpu')
            logits, demands = self._predict(inputs)
            lengths = logits.argmax(dim=-1).tolist()
            demands = demands.tolist()
        by_router = {}
        for router, predicted_lengths, predicted_demands in zip(routers, lengths, demands):
            by_router[router] = tuple(
                self._probe(position, router, length + self.min_vnfs, features)
                for position, (length, features) in enumerate(zip(predicted_lengths, predicted_demands))
            )
        return {dc: by_router[router] for dc, router in self.gateways.items()}

    def _probe(self, position, ingress, length, features):
        resources = [[max(self.minimum[k], self.scale[k] * features[3 * index + k])
                      for k in range(3)] for index in range(length)]
        vnfs = tuple(VNF(cpu, memory) for cpu, memory, _ in resources)
        bandwidths = tuple(bandwidth for _, _, bandwidth in resources)
        if self.return_to_ingress:
            bandwidths += (max(self.minimum[2], self.scale[2] * features[-1]),)
        return Request(-position - 1, 0.0, 0.0, ingress, vnfs, bandwidths, None,
                       self.processing_delay_ms, self.return_to_ingress)
