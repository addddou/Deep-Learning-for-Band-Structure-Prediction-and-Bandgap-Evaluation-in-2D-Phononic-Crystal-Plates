function data = generate_band_data(overrides)
% 从 COMSOL 2D 板模型 (ai.mph) 生成能带数据。请在 COMSOL with MATLAB 中运行。
% 在 MATLAB 命令窗口输入 generate_band_data 即可开始。
% 相同配置继续对应批次，修改配置会在同一目录创建新的批次检查点。
% 所有批次的训练数据统一写入 band_training.csv。
% 仅重建训练表可运行 generate_band_data(struct('exportOnly', true))。

%% 用户设置
scriptDir = fileparts(mfilename('fullpath'));
cfg.modelPath = fullfile(scriptDir, 'ai.mph');
cfg.outputDir = fullfile(scriptDir, 'band_data');
cfg.exportOnly = false;
cfg.sampleCount = 100000;         % 几何样本数，建议先用 1 试跑
cfg.randomSeed = 44;         % 拉丁超立方抽样种子
cfg.dRangeMm = [1, 3];
cfg.hRangeMm = [3, 5.5];     % 对应物理场 plate/to1 板厚
cfg.rRangeMm = [2, 4.5];
cfg.thetaRangeDeg = [0, 30];
cfg.qValues = 0:0.05:3;      % Γ–M–K–Γ，转折点 q = 0、1、2、3
cfg.modeCount = 6;           % 每个 q 点求解的模态数
cfg.shiftKHz = 52;           % 特征频率搜索中心

%% 初始化
if nargin == 1
    cfg = applyOverrides(cfg, overrides);
end
cfg = validateConfig(cfg);
if ~isfolder(cfg.outputDir)
    [ok, message] = mkdir(cfg.outputDir);
    assert(ok, 'BandData:OutputDirectory', '%s', message);
end
% Resolve against MATLAB's current folder before passing paths to Java NIO.
[ok, folderInfo] = fileattrib(cfg.outputDir);
assert(ok, 'BandData:OutputDirectory', '无法定位输出目录 %s。', cfg.outputDir);
cfg.outputDir = folderInfo.Name;
directoryLock = lockOutputDirectory(cfg.outputDir); %#ok<NASGU>
csvPath = fullfile(cfg.outputDir, 'band_training.csv');
checkpoints = [dir(fullfile(cfg.outputDir, 'band_data.mat')); ...
    dir(fullfile(cfg.outputDir, 'band_data_batch_*.mat'))];
assert(~isempty(checkpoints) || ~isfile(csvPath), 'BandData:ExistingCsv', ...
    '输出目录已有 CSV，请将配套 MAT 检查点放回该目录。');
if ~isempty(checkpoints)
    rebuildTraining(checkpoints, csvPath, cfg.qValues);
end
if cfg.exportOnly
    assert(~isempty(checkpoints), 'BandData:NoCheckpoints', '该目录没有可导出的 MAT 检查点。');
    data = [];
    return
end

modelFile = dir(cfg.modelPath);
config = rmfield(cfg, {'outputDir', 'exportOnly'});
config.modelBytes = modelFile.bytes;
config.modelModified = modelFile.datenum;
[matPath, data] = findBatch(cfg.outputDir, checkpoints, config);
if ~isempty(data) && all(data.status == "success")
    fprintf('已复用 %d 组样本。检查点 %s\n', cfg.sampleCount, matPath);
    return
end

assert(exist('mphload', 'file') ~= 0, 'BandData:LiveLinkRequired', ...
    '请从 COMSOL with MATLAB 启动 MATLAB，或用 mphstart 连接 COMSOL Server。');
modelTag = ['BandData_' strrep(char(java.util.UUID.randomUUID()), '-', '')];
model = mphload(cfg.modelPath, modelTag);
modelCleanup = onCleanup(@() removeModel(modelTag));
study = model.study('std1');
eigen = study.feature('eig');
plotGroup = model.result('pg2');
plotFeature = plotGroup.feature('glob1');
plotExpressions = plotFeature.getStringArray('expr');
plotExpression = char(plotExpressions(1));
threshold = regexp(plotExpression, '>\s*(\d+(?:\.\d+)?)\s*,', 'tokens', 'once');
assert(~isempty(threshold) && str2double(threshold{1}) == 0.1, ...
    'BandData:PlotFilter', 'pg2 的面外位移筛选阈值应为 0.1。');
datasetTag = char(plotGroup.getString('data'));

aMm = model.param.evaluate('a', 'mm');
assert(isfinite(aMm) && aMm > 0, 'BandData:LatticeConstant', ...
    '晶格常数 a 必须为正数。');
if isempty(data)
    data = initializeData(cfg, aMm);
    saveCheckpoint(matPath, data, config);
    if isempty(checkpoints)
        rebuildTraining(dir(matPath), csvPath, cfg.qValues);
    end
end

eigen.set('neigsactive', true);
eigen.set('neigs', cfg.modeCount);
eigen.set('shiftactive', true);
eigen.set('shift', sprintf('%.17g[kHz]', cfg.shiftKHz));
eigen.set('useparam', 'on');
eigen.set('pname', {'q'});
eigen.set('punit', {''});
eigen.set('plistarr', {strtrim(sprintf('%.17g ', cfg.qValues))});

%% 求解并保存
pendingIds = find(data.status ~= "success").';
for sampleId = pendingIds
    sample = data.geometry{sampleId, {'d_mm', 'h_mm', 'r_mm', 'theta_deg'}};
    fprintf('求解样本 %d/%d  d=%.4g mm  h=%.4g mm  r=%.4g mm  theta=%.4g deg\n', ...
        sampleId, cfg.sampleCount, sample);
    data.status(sampleId) = "running";
    data.error_message(sampleId) = "";
    saveCheckpoint(matPath, data, config);
    try
        prepareGeometry(model, sample);
        clearStudySolutions(model, study, datasetTag);
        study.run(false);
        [frequency, rawFrequency, fraction] = readSweep(model, study, datasetTag, ...
            plotExpression, cfg.qValues, cfg.modeCount, sample);
        data.f_kHz(:, :, sampleId) = frequency;
        data.f_raw_kHz(:, :, sampleId) = rawFrequency;
        data.w_fraction(:, :, sampleId) = fraction;
        data.status(sampleId) = "success";
    catch exception
        data.status(sampleId) = "failed";
        data.error_message(sampleId) = string(getReport(exception, 'extended', ...
            'hyperlinks', 'off'));
        warning('BandData:SampleFailed', '样本 %d 求解失败：%s', ...
            sampleId, exception.message);
    end
    saveCheckpoint(matPath, data, config);
    if data.status(sampleId) == "success"
        [fileId, message] = fopen(csvPath, 'at');
        assert(fileId >= 0, 'BandData:CsvOpen', '%s', message);
        fileCleanup = onCleanup(@() fclose(fileId));
        writeTrainingRows(fileId, data, sampleId);
        clear fileCleanup
    end
    fprintf('样本 %d/%d [%s]\n', sampleId, cfg.sampleCount, data.status(sampleId));
end
successCount = nnz(data.status == "success");
fprintf('成功 %d/%d 组。输出目录 %s\n', successCount, cfg.sampleCount, cfg.outputDir);
if successCount < cfg.sampleCount
    warning('BandData:Incomplete', ...
        '部分样本需要重试。请查看 %s 中的 data.error_message。', matPath);
end
end

function cfg = applyOverrides(cfg, overrides)
% 函数也接受配置结构体，例如 generate_band_data(struct('sampleCount', 2))。
validateattributes(overrides, {'struct'}, {'scalar'});
fields = fieldnames(overrides);
for i = 1:numel(fields)
    field = fields{i};
    assert(isfield(cfg, field), 'BandData:UnknownOption', '未知设置 %s。', field);
    cfg.(field) = overrides.(field);
end
end

function cfg = validateConfig(cfg)
validateattributes(cfg.exportOnly, {'logical'}, {'scalar'});
cfg.modelPath = char(string(cfg.modelPath));
cfg.outputDir = char(string(cfg.outputDir));
assert(isrow(cfg.modelPath) && isfile(cfg.modelPath), ...
    'BandData:ModelFile', '无法找到模型文件 %s。', cfg.modelPath);
assert(isrow(cfg.outputDir) && ~isempty(strtrim(cfg.outputDir)), ...
    'BandData:OutputDirectory', '请填写输出目录。');
validateattributes(cfg.sampleCount, {'numeric'}, {'real', 'finite', 'scalar', 'integer', 'positive'});
validateattributes(cfg.randomSeed, {'numeric'}, ...
    {'real', 'finite', 'scalar', 'integer', 'nonnegative', '<=', 2^32 - 1});
validateattributes(cfg.modeCount, {'numeric'}, {'real', 'finite', 'scalar', 'integer', 'positive'});
validateattributes(cfg.shiftKHz, {'numeric'}, {'real', 'finite', 'scalar', 'nonnegative'});
validateattributes(cfg.qValues, {'numeric'}, ...
    {'real', 'finite', 'vector', 'nonempty', 'increasing', '>=', 0, '<=', 3});
cfg.qValues = double(cfg.qValues(:).');
assert(isequal(cfg.qValues, 0:0.05:3), 'BandData:TrainingGrid', ...
    '训练数据要求固定的 q = 0:0.05:3。');
for field = {'dRangeMm', 'hRangeMm', 'rRangeMm', 'thetaRangeDeg'}
    name = field{1};
    range = cfg.(name);
    validateattributes(range, {'numeric'}, {'real', 'finite', 'numel', 2}, mfilename, name);
    assert(range(1) <= range(2), 'BandData:ParameterRange', '%s 的下界应小于或等于上界。', name);
    cfg.(name) = double(range(:).');
end
assert(all([cfg.dRangeMm, cfg.hRangeMm, cfg.rRangeMm] > 0), ...
    'BandData:ParameterRange', 'd、h、r 的取值须为正。');
end

function data = initializeData(cfg, aMm)
ranges = [cfg.dRangeMm; cfg.hRangeMm; cfg.rRangeMm; cfg.thetaRangeDeg];
n = cfg.sampleCount;
stream = RandStream('mt19937ar', 'Seed', cfg.randomSeed);
samples = zeros(n, size(ranges, 1));
for column = 1:size(ranges, 1)
    layers = randperm(stream, n).';
    unitSample = (layers - 1 + rand(stream, n, 1)) / n;
    samples(:, column) = ranges(column, 1) + unitSample * diff(ranges(column, :));
end
data.geometry = array2table([(1:n).', samples, samples(:, 1:3) / aMm], ...
    'VariableNames', {'sample_id', 'd_mm', 'h_mm', 'r_mm', 'theta_deg', ...
    'd_over_a', 'h_over_a', 'r_over_a'});
data.a_mm = aMm;
data.q = cfg.qValues(:);
data.mode_index = 1:cfg.modeCount;
data.f_kHz = nan(numel(data.q), cfg.modeCount, n);
data.f_raw_kHz = data.f_kHz;
data.w_fraction = data.f_kHz;
data.status = repmat("pending", n, 1);
data.error_message = strings(n, 1);
end

function prepareGeometry(model, sample)
model.param.set('d', sprintf('%.17g[mm]', sample(1)));
model.param.set('r', sprintf('%.17g[mm]', sample(3)));
model.param.set('theta', sprintf('%.17g[deg]', sample(4)));

component = model.component('comp1');
component.physics('plate').feature('to1').set('d', sprintf('%.17g[mm]', sample(2)));

geometry = component.geom('geom1');
geometry.run();
a = model.param.evaluate('a', char(geometry.lengthUnit()));
tol = 1e-7 * a;
normals = [1, 0; 0.5, sqrt(3)/2; -0.5, sqrt(3)/2];
for i = 1:size(normals, 1)
    tag = sprintf('pc%d', i);
    periodic = component.physics('plate').feature(tag);
    selection = mphgetselection(periodic.selection());
    pair = selection.entities;
    sides = arrayfun(@(id) hexSide(model, id, normals(i, :), a, tol), pair);
    if ~isequal(sort(sides(:)).', [-1, 1])
        ids = 1:double(geometry.getNBoundaries());
        sides = arrayfun(@(id) hexSide(model, id, normals(i, :), a, tol), ids);
        assert(nnz(sides == -1) == 1 && nnz(sides == 1) == 1, ...
            'BandData:PeriodicBoundary', '找不到 %s 对应的唯一一对六边形周期边。', tag);
        periodic.selection().set(ids(sides ~= 0));
    end
end
end

function side = hexSide(model, id, normal, a, tol)
points = mphgetcoords(model, 'geom1', 'boundary', id);
side = 0;
if isempty(points)
    return
end
span = hypot(max(points(1, :)) - min(points(1, :)), ...
    max(points(2, :)) - min(points(2, :)));
if span <= tol
    return
end
offsets = normal * points(1:2, :);
if all(abs(offsets - a/2) <= tol)
    side = 1;
elseif all(abs(offsets + a/2) <= tol)
    side = -1;
end
end

function clearStudySolutions(model, study, datasetTag)
dataset = model.result.dataset(datasetTag);
tags = string(study.getSolverSequences('All'));
tags = [tags(:); string(dataset.getString('solution'))];
for tag = unique(tags(:)).'
    if strlength(tag) > 0 && tag ~= "none"
        model.sol(char(tag)).clearSolutionData();
    end
end
end

function [frequency, rawFrequency, fraction] = readSweep(model, study, datasetTag, ...
    plotExpression, qValues, modeCount, sample)
ratioExpression = 'intop1(w*conj(w))/intop1(u*conj(u)+v*conj(v)+w*conj(w))';
solutionTag = char(model.result.dataset(datasetTag).getString('solution'));
studySols = string(study.getSolverSequences('All'));
assert(~isempty(solutionTag) && ~strcmp(solutionTag, 'none') && ...
    ismember(string(solutionTag), studySols), ...
    'BandData:SolutionDataset', '预期 %s 数据集对应 std1 的有效解。', datasetTag);

expressions = {'q', plotExpression, 'freq', ratioExpression, 'd', 'r', 'theta'};
units = {'1', 'kHz', 'kHz', '1', 'mm', 'mm', 'deg'};
[qAll, fAll, rawAll, ratioAll, dAll, rAll, thetaAll] = mphglobal(model, expressions, ...
    'dataset', datasetTag, ...
    'unit', units, 'complexout', 'off', 'matherr', 'off');

expectedTotal = numel(qValues) * modeCount;
assert(numel(qAll) == expectedTotal, 'BandData:IncompleteSweep', ...
    '特征解总数 (%d) 与预期 q*modeCount (%d) 不符。', numel(qAll), expectedTotal);
actualGeometry = [dAll(:), rAll(:), thetaAll(:)];
assert(all(abs(actualGeometry - sample([1, 3, 4])) <= 1e-8, 'all') && ...
    all(isfinite(rawAll)) && all(isfinite(ratioAll)), 'BandData:InvalidSolution', ...
    '几何参数、频率或面外位移占比包含无效值。');

frequency = nan(numel(qValues), modeCount);
rawFrequency = frequency;
fraction = frequency;
for qIndex = 1:numel(qValues)
    mask = abs(qAll(:) - qValues(qIndex)) <= 1e-9;
    assert(nnz(mask) == modeCount, 'BandData:IncompleteSweep', ...
        'q = %.9g 的本征解数量 (%d) 与预期 (%d) 不符。', qValues(qIndex), nnz(mask), modeCount);
    frequency(qIndex, :) = fAll(mask).';
    rawFrequency(qIndex, :) = rawAll(mask).';
    fraction(qIndex, :) = ratioAll(mask).';
end
end

function guard = lockOutputDirectory(outputDir)
lockPath = fullfile(outputDir, '.band_data.lock');
file = java.io.RandomAccessFile(lockPath, 'rw');
guard = onCleanup(@() file.close());
try
    lock = file.getChannel().tryLock();
catch exception
    error('BandData:OutputLocked', '无法锁定输出目录 %s。\n%s', outputDir, exception.message);
end
assert(~isempty(lock), 'BandData:OutputLocked', '另一个进程正在写入 %s。', outputDir);
end

function saveCheckpoint(path, data, config)
tempPath = [tempname(fileparts(path)) '.mat'];
cleanup = onCleanup(@() deleteTemporary(tempPath));
save(tempPath, 'data', 'config');
replaceOutput(tempPath, path);
end

function [path, data] = findBatch(outputDir, checkpoints, config)
for checkpoint = checkpoints.'
    path = fullfile(checkpoint.folder, checkpoint.name);
    saved = load(path, 'config');
    if isequaln(saved.config, config)
        saved = load(path, 'data');
        data = saved.data;
        return
    end
end

data = [];
path = fullfile(outputDir, 'band_data.mat');
if isfile(path)
    batchNumber = 2;
    path = fullfile(outputDir, sprintf('band_data_batch_%06d.mat', batchNumber));
    while isfile(path)
        batchNumber = batchNumber + 1;
        path = fullfile(outputDir, sprintf('band_data_batch_%06d.mat', batchNumber));
    end
end
end

function rebuildTraining(checkpoints, path, qValues)
tempPath = [tempname(fileparts(path)) '.csv'];
tempCleanup = onCleanup(@() deleteTemporary(tempPath));
[fileId, message] = fopen(tempPath, 'wt');
assert(fileId >= 0, 'BandData:CsvOpen', '%s', message);
fileCleanup = onCleanup(@() fclose(fileId));
geometryColumns = {'d_mm', 'h_mm', 'r_mm', 'theta_deg'};
frequencyColumns = compose("f_%03d", repelem(1:numel(qValues), 2)) + ...
    repmat(["_low_kHz", "_high_kHz"], 1, numel(qValues));
columns = [string(geometryColumns), frequencyColumns];
fprintf(fileId, '%s\n', char(strjoin(columns, ',')));
for checkpoint = checkpoints.'
    saved = load(fullfile(checkpoint.folder, checkpoint.name), 'data');
    data = saved.data;
    assert(isequal(data.q(:).', qValues), 'BandData:TrainingGrid', ...
        '检查点 %s 的 q 网格与训练表不同。', checkpoint.name);
    writeTrainingRows(fileId, data, find(data.status == "success").');
end
[message, code] = ferror(fileId);
assert(code == 0, 'BandData:CsvWrite', '%s', message);
clear fileCleanup
replaceOutput(tempPath, path);
end

function writeTrainingRows(fileId, data, sampleIds)
geometryColumns = {'d_mm', 'h_mm', 'r_mm', 'theta_deg'};
rowFormat = [repmat('%.17g,', 1, numel(geometryColumns) + 2*numel(data.q) - 1) '%.17g\n'];
for sampleId = sampleIds
    frequency = data.f_raw_kHz(:, :, sampleId);
    valid = isfinite(frequency) & data.w_fraction(:, :, sampleId) > 0.1;
    missing = sum(valid, 2) < 2;
    if any(missing)
        warning('BandData:MissingTrainingFrequencies', ...
            '样本 %d 缺少两个有效频率，已跳过。对应 q 为 %s。', ...
            sampleId, strtrim(sprintf('%.8g ', data.q(missing))));
        continue
    end
    frequency(~valid) = inf;
    frequency = sort(frequency, 2);
    selected = frequency(:, 1:2);
    % Γ 的近零刚体模态可能通过面外筛选，用相邻点续接高频支。
    for gammaIndex = [1, numel(data.q)]
        neighbor = gammaIndex + sign(numel(data.q)/2 - gammaIndex);
        candidates = frequency(gammaIndex, 2:end);
        [~, match] = min(abs(candidates - selected(neighbor, 2)));
        selected(gammaIndex, 2) = candidates(match);
    end
    pairs = reshape(selected.', 1, []);
    fprintf(fileId, rowFormat, [data.geometry{sampleId, geometryColumns}, pairs]);
end
[message, code] = ferror(fileId);
assert(code == 0, 'BandData:CsvWrite', '%s', message);
end

function replaceOutput(source, destination)
options = javaArray('java.nio.file.CopyOption', 2);
options(1) = java.nio.file.StandardCopyOption.ATOMIC_MOVE;
options(2) = java.nio.file.StandardCopyOption.REPLACE_EXISTING;
java.nio.file.Files.move(java.io.File(source).toPath(), ...
    java.io.File(destination).toPath(), options);
end

function deleteTemporary(path)
if isfile(path)
    delete(path);
end
end

function removeModel(tag)
try
    com.comsol.model.util.ModelUtil.remove(tag);
catch exception
    warning('BandData:ModelCleanup', '无法释放本次加载的模型：%s', exception.message);
end
end
