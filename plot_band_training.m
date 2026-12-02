function fig = plot_band_training(csvPath, sampleId)
% 默认绘制 band_data/band_training.csv 中的第 1 组训练数据。
% 可用 plot_band_training([], 5) 查看第 5 组，或传入 'all' 叠画全部。
% 也可传入其他 band_training.csv 或同列结构的 Excel 工作簿。
if nargin < 1 || isempty(csvPath)
    csvPath = fullfile(fileparts(mfilename('fullpath')), 'band_data', 'band_training.csv');
end
if nargin < 2
    sampleId = 2322;
end

bands = readtable(csvPath);
if isequal(string(sampleId), "all")
    sampleId = 1:height(bands);
end
validateattributes(sampleId, {'numeric'}, ...
    {'vector', 'nonempty', 'integer', 'positive', '<=', height(bands)});
q = (0:0.05:3).';
indices = (1:numel(q)).';
inputs = ["d_mm", "h_mm", "r_mm", "theta_deg"];
low = compose("f_%03d_low_kHz", indices);
high = compose("f_%03d_high_kHz", indices);
columns = [inputs, low.', high.'];
assert(all(ismember(columns, string(bands.Properties.VariableNames))), ...
    'BandPlot:MissingColumns', '训练表缺少几何参数或频率列。');
lowFrequency = bands{sampleId, low.'};
highFrequency = bands{sampleId, high.'};
validateattributes(lowFrequency, {'numeric'}, {'real', 'finite'});
validateattributes(highFrequency, {'numeric'}, {'real', 'finite'});

fig = figure('Color', 'w', 'Name', '能带图', 'NumberTitle', 'off');
ax = axes(fig);
hold(ax, 'on');
colors = lines(numel(sampleId));
for i = 1:numel(sampleId)
    plot(ax, q, lowFrequency(i, :), '-', 'Color', colors(i, :), ...
        'LineWidth', 1.2, 'DisplayName', sprintf('样本 %d', sampleId(i)));
    plot(ax, q, highFrequency(i, :), '--', 'Color', colors(i, :), ...
        'LineWidth', 1.2, 'HandleVisibility', 'off');
end
xlim(ax, [0, 3]);
xticks(ax, 0:3);
xticklabels(ax, {'\Gamma', 'M', 'K', '\Gamma'});
ylabel(ax, '频率 (kHz)');
if isscalar(sampleId)
    geometry = bands{sampleId, inputs};
    title(ax, sprintf('样本 %d   d=%.3g mm   h=%.3g mm   r=%.3g mm   θ=%.3g°', ...
        sampleId, geometry));
else
    title(ax, sprintf('%d 组样本的能带图', numel(sampleId)));
    legend(ax, 'Location', 'eastoutside');
end
xlabel(ax, '实线为低频，虚线为高频');
grid(ax, 'on');
box(ax, 'on');
end
