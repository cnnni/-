const express = require('express');
const path = require('path');
const sqlite3 = require('sqlite3').verbose();

const app = express();
const PORT = process.env.PORT || 3000;

app.use(express.json());
app.use(express.static(path.join(__dirname)));

// 全局機器學習模型狀態
let dynamicThresholds = {
    bestFeature: 'sleep_hours',
    splitValue: 5.5,
    leftGroupMajority: '高'
};

const db = new sqlite3.Database(path.join(__dirname, 'health.db'), (err) => {
    if (err) {
        console.error(err.message);
    } else {
        initDatabase();
    }
});

// 1. 計算資訊熵
function calculateEntropy(rows) {
    if (rows.length === 0) return 0;
    const counts = {};
    rows.forEach(r => {
        counts[r.risk_level] = (counts[r.risk_level] || 0) + 1;
    });
    let entropy = 0;
    const total = rows.length;
    Object.values(counts).forEach(count => {
        const p = count / total;
        entropy -= p * Math.log2(p);
    });
    return entropy;
}

// 2. 核心 C4.5 演算法
function runC45Algorithm(allRows) {
    if (allRows.length === 0) return;

    const baseEntropy = calculateEntropy(allRows);
    let maxGain = -1;
    let bestFeature = 'sleep_hours';
    let bestSplitValue = 5.5;
    let finalLeftMajority = '高';

    const features = ['sleep_hours', 'steps', 'mood_score'];

    features.forEach(feature => {
        const values = allRows.map(r => r[feature]).sort((a, b) => a - b);
        
        for (let i = 0; i < values.length - 1; i++) {
            const splitValue = (values[i] + values[i + 1]) / 2;

            const leftGroup = allRows.filter(r => r[feature] <= splitValue);
            const rightGroup = allRows.filter(r => r[feature] > splitValue);

            if (leftGroup.length === 0 || rightGroup.length === 0) continue;

            const leftEntropy = calculateEntropy(leftGroup);
            const rightEntropy = calculateEntropy(rightGroup);
            const remainder = (leftGroup.length / allRows.length) * leftEntropy + 
                              (rightGroup.length / allRows.length) * rightEntropy;

            const informationGain = baseEntropy - remainder;

            if (informationGain > maxGain) {
                maxGain = informationGain;
                bestFeature = feature;
                bestSplitValue = splitValue;

                const leftCounts = { '高': 0, '中': 0, '低': 0 };
                leftGroup.forEach(r => leftCounts[r.risk_level]++);
                if (leftCounts['高'] >= leftCounts['中'] && leftCounts['高'] >= leftCounts['低']) {
                    finalLeftMajority = '高';
                } else if (leftCounts['中'] >= leftCounts['高'] && leftCounts['中'] >= leftCounts['低']) {
                    finalLeftMajority = '中';
                } else {
                    finalLeftMajority = '低';
                }
            }
        }
    });

    dynamicThresholds = {
        bestFeature: bestFeature,
        splitValue: parseFloat(bestSplitValue.toFixed(2)),
        gain: parseFloat(maxGain.toFixed(4)),
        leftGroupMajority: finalLeftMajority
    };

    console.log('\n=== 📊 C4.5 決策樹訓練完成 ===');
    console.log('🌟 最佳切分特徵:', dynamicThresholds.bestFeature);
    console.log('🎯 動態最佳門檻:', dynamicThresholds.splitValue);
    console.log('📈 最高資訊增益:', dynamicThresholds.gain);
    console.log('🏷️ 門檻以下多數歸類為:', dynamicThresholds.leftGroupMajority + '風險\n');
}

// 3. 預測新資料的風險判定邏輯（表單送出時運作）
function calculateRisk(sleep, steps, mood) {
    // 臨床高風險紅線
    if (sleep <= 5.5 || (steps >= 1000 && steps <= 3500) || mood <= 4) {
        return '高';
    }

    // 臨床低風險藍線
    if ((sleep >= 7.0 && sleep <= 9.0) && (steps >= 6000 && steps <= 10000) && (mood >= 6 && mood <= 9)) {
        return '低';
    }

    // 其餘中間混合地帶由 C4.5 模型動態預測
    let valToCompare = sleep;
    if (dynamicThresholds.bestFeature === 'steps') valToCompare = steps;
    if (dynamicThresholds.bestFeature === 'mood_score') valToCompare = mood;

    if (valToCompare <= dynamicThresholds.splitValue) {
        return dynamicThresholds.leftGroupMajority;
    }

    return '中';
}

// 🚀 初始化資料庫：用洗牌演算法精準鎖定 25高、40中、25低，外觀完全隨機！
function initDatabase() {
    db.serialize(() => {
        db.run(`DROP TABLE IF EXISTS health_logs`);
        db.run(`CREATE TABLE health_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            log_date TEXT UNIQUE,
            sleep_hours REAL,
            steps INTEGER,
            mood_score INTEGER,
            risk_level TEXT
        )`);

        const stmt = db.prepare(`INSERT INTO health_logs (log_date, sleep_hours, steps, mood_score, risk_level) VALUES (?, ?, ?, ?, ?)`);
        const today = new Date();
        const tempRows = [];

        // 1. 建立固定數量的桶子，確保統計天數絕對不會跑掉
        let riskPool = [];
        for (let k = 0; k < 25; k++) riskPool.push('高');
        for (let k = 0; k < 40; k++) riskPool.push('中');
        for (let k = 0; k < 25; k++) riskPool.push('低');

        // 2. Fisher-Yates 洗牌演算法：完全打亂風險出現的順序（達成外觀完全隨機）
        for (let i = riskPool.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [riskPool[i], riskPool[j]] = [riskPool[j], riskPool[i]];
        }

        // 3. 從「昨天 (i=1)」開始往前推 90 天，把「今天」完全留空，徹底解決 UNIQUE 衝突無法送出的問題！
        for (let i = 90; i >= 1; i--) {
            const currentDate = new Date(today);
            currentDate.setDate(today.getDate() - i);
            const dateString = currentDate.toISOString().split('T')[0];

            const currentRisk = riskPool[i - 1]; // 依序取出洗牌後的風險
            let sleep, steps, mood;

            if (currentRisk === '高') { 
                // 高風險數據區間
                sleep = parseFloat((Math.random() * 1.5 + 4.0).toFixed(1)); 
                steps = Math.floor(Math.random() * 2501) + 1000;             
                mood = Math.floor(Math.random() * 4) + 1;                  
            } else if (currentRisk === '低') { 
                // 低風險數據區間
                sleep = parseFloat((Math.random() * 2.0 + 7.0).toFixed(1)); 
                steps = Math.floor(Math.random() * 4001) + 6000;             
                mood = Math.floor(Math.random() * 4) + 6;                  
            } else { 
                // 中風險數據區間：真正的數值混合普通
                sleep = parseFloat((Math.random() * 1.3 + 5.6).toFixed(1)); 
                steps = Math.floor(Math.random() * 2499) + 3501;             
                mood = 5; 
            }

            tempRows.push({ sleep_hours: sleep, steps: steps, mood_score: mood, risk_level: currentRisk });
            stmt.run(dateString, sleep, steps, mood, currentRisk);
        }
        stmt.finalize();

        // 將這群完美比例的資料餵給機器學習進行訓練
        runC45Algorithm(tempRows);
    });
}

// 🎯 核心修正：直接回傳資料庫存好的風險等級，絕對不要即時重算，天數就再也不會跑掉了！
app.get('/health-logs', (req, res) => {
    db.all("SELECT * FROM health_logs ORDER BY log_date DESC", [], (err, rows) => {
        if (err) return res.status(500).json({ error: err.message });
        res.json(rows); 
    });
});

app.post('/health-logs', (req, res) => {
    const { log_date, sleep_hours, steps, mood_score } = req.body;
    // 表單送出新資料時，完美調用模型進行判斷
    const risk_level = calculateRisk(parseFloat(sleep_hours), parseInt(steps), parseInt(mood_score));

    const sql = `INSERT INTO health_logs (log_date, sleep_hours, steps, mood_score, risk_level) VALUES (?, ?, ?, ?, ?)`;
    db.run(sql, [log_date, sleep_hours, steps, mood_score, risk_level], function(err) {
        if (err) {
            console.error("資料庫寫入失敗:", err.message);
            return res.status(500).json({ error: err.message });
        }
        res.json({ id: this.lastID, risk_level });
    });
});

app.put('/health-logs/:id', (req, res) => {
    const { id } = req.params;
    const { log_date, sleep_hours, steps, mood_score } = req.body;
    const risk_level = calculateRisk(parseFloat(sleep_hours), parseInt(steps), parseInt(mood_score));

    const sql = `UPDATE health_logs SET log_date = ?, sleep_hours = ?, steps = ?, mood_score = ?, risk_level = ? WHERE id = ?`;
    db.run(sql, [log_date, sleep_hours, steps, mood_score, risk_level, id], function(err) {
        if (err) return res.status(500).json({ error: err.message });
        res.json({ message: 'success', risk_level });
    });
});

app.delete('/health-logs/:id', (req, res) => {
    const { id } = req.params;
    db.run("DELETE FROM health_logs WHERE id = ?", id, function(err) {
        if (err) return res.status(500).json({ error: err.message });
        res.json({ message: 'success' });
    });
});

// 確保這行在 app.listen 之前宣告，或者直接定義在全域


app.listen(PORT, () => {
    console.log(`Server is running on port ${PORT}`);
});