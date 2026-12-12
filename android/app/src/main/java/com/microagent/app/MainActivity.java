package com.microagent.app;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.os.Bundle;
import android.view.Gravity;
import android.view.View;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final String MODEL_NAME = "micro_agent_v6_1_phone_i8.magent";
    private LinearLayout chatContainer;
    private ScrollView scrollView;
    private EditText inputBox;
    private Button sendBtn;
    private TextView statusText;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private Process workerProc;
    private BufferedWriter workerIn;
    private BufferedReader workerOut;
    private File workspaceDir;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#0F1117"));
        root.setPadding(24, 32, 24, 24);

        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setPadding(0, 0, 0, 16);

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        titleCol.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        TextView title = new TextView(this);
        title.setText("MicroAgent v6.1 Phone (8.1M INT8)");
        title.setTextColor(Color.parseColor("#F1F5F9"));
        title.setTextSize(18);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(title);

        statusText = new TextView(this);
        statusText.setText("Booting Rust engine...");
        statusText.setTextColor(Color.parseColor("#94A3B8"));
        statusText.setTextSize(12);
        titleCol.addView(statusText);

        Button resetBtn = new Button(this);
        resetBtn.setText("Reset");
        resetBtn.setTextColor(Color.WHITE);
        resetBtn.setBackgroundColor(Color.parseColor("#334155"));
        resetBtn.setOnClickListener(v -> resetChat());

        header.addView(titleCol);
        header.addView(resetBtn);
        root.addView(header);

        scrollView = new ScrollView(this);
        scrollView.setLayoutParams(new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));
        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        scrollView.addView(chatContainer);
        root.addView(scrollView);

        LinearLayout inputRow = new LinearLayout(this);
        inputRow.setOrientation(LinearLayout.HORIZONTAL);
        inputRow.setPadding(0, 16, 0, 0);

        inputBox = new EditText(this);
        inputBox.setHint("Ask code, math, or security...");
        inputBox.setHintTextColor(Color.parseColor("#64748B"));
        inputBox.setTextColor(Color.WHITE);
        inputBox.setBackgroundColor(Color.parseColor("#1E293B"));
        inputBox.setPadding(24, 20, 24, 20);
        inputBox.setLayoutParams(new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        sendBtn = new Button(this);
        sendBtn.setText("Send");
        sendBtn.setEnabled(false);
        sendBtn.setTextColor(Color.WHITE);
        sendBtn.setBackgroundColor(Color.parseColor("#2563EB"));
        sendBtn.setOnClickListener(v -> sendMessage());

        inputRow.addView(inputBox);
        inputRow.addView(sendBtn);
        root.addView(inputRow);

        setContentView(root);
        executor.execute(this::initWorker);
    }

    private void initWorker() {
        try {
            File staleModel = new File(getFilesDir(), "micro_agent_v6_pro_ultra_i8.magent");
            File staleModel0 = new File(getFilesDir(), "micro_agent_v6_pro_best_i8.magent");
            if (staleModel0.exists()) staleModel0.delete();
            if (staleModel.exists()) staleModel.delete();
            File modelFile = new File(getFilesDir(), MODEL_NAME);
            if (!modelFile.exists() || modelFile.length() == 0) {
                runOnUiThread(() -> statusText.setText("Extracting bundled 8.28 MiB INT8 model..."));
                try (InputStream in = getAssets().open(MODEL_NAME);
                     FileOutputStream out = new FileOutputStream(modelFile)) {
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }
            }
            workspaceDir = new File(getFilesDir(), "workspace");
            if (!workspaceDir.exists()) workspaceDir.mkdirs();

            String binPath = getApplicationInfo().nativeLibraryDir + "/libmicroagent.so";
            ProcessBuilder pb = new ProcessBuilder(binPath, "sample-worker", "--model", modelFile.getAbsolutePath());
            pb.redirectErrorStream(false);
            workerProc = pb.start();
            workerIn = new BufferedWriter(new OutputStreamWriter(workerProc.getOutputStream(), StandardCharsets.UTF_8));
            workerOut = new BufferedReader(new InputStreamReader(workerProc.getInputStream(), StandardCharsets.UTF_8));

            runOnUiThread(() -> {
                statusText.setText("Ready · 8.28 MiB INT8 · ARM64");
                sendBtn.setEnabled(true);
                addBubble("MicroAgent v6.1 Phone ready! Bundled 8.28 MiB INT8 model loaded locally.", false);
            });
        } catch (Exception e) {
            runOnUiThread(() -> statusText.setText("Init error: " + e.getMessage()));
        }
    }

    private static String unescapeField(String s) {
        StringBuilder sb = new StringBuilder(s.length());
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '\\' && i + 1 < s.length()) {
                char nxt = s.charAt(++i);
                if (nxt == 'n') sb.append('\n');
                else if (nxt == 't') sb.append('\t');
                else if (nxt == '\\') sb.append('\\');
                else { sb.append('\\'); sb.append(nxt); }
            } else {
                sb.append(c);
            }
        }
        return sb.toString();
    }

    private void sendMessage() {
        String prompt = inputBox.getText().toString().trim();
        if (prompt.isEmpty() || workerIn == null) return;
        inputBox.setText("");
        sendBtn.setEnabled(false);
        addBubble(prompt, true);
        statusText.setText("Thinking...");

        executor.execute(() -> {
            try {
                String clean = prompt.replace("\t", " ").replace("\r", "").replace("\n", "\\n");
                // 9-field sample-worker protocol:
                // workspace \t init_mem \t temp \t top_k \t min_p \t rep_pen \t seed \t keep_hist \t prompt
                workerIn.write(workspaceDir.getAbsolutePath() + "\t\t0.0\t0\t0.0\t1.0\t0\t1\t" + clean + "\n");
                workerIn.flush();
                String line = workerOut.readLine();
                if (line == null) throw new IllegalStateException("Worker exited");
                // Output: valid_syntax \t tokens \t model_ms \t called_csv \t mem_kv \t escaped_answer \t escaped_trace
                String[] parts = line.split("\t", 7);
                if (parts.length < 6) throw new IllegalStateException("Bad reply: " + line);
                int tokens = Integer.parseInt(parts[1].trim());
                double modelMs = Double.parseDouble(parts[2].trim());
                double tokS = modelMs > 0.01 ? (tokens * 1000.0 / modelMs) : 0.0;
                String called = parts[3].trim();
                String ans = unescapeField(parts[5]);
                String toolNote = called.isEmpty() ? "" : (" · tools: " + called);
                runOnUiThread(() -> {
                    addBubble(ans.isEmpty() ? "(empty response)" : ans, false);
                    statusText.setText(String.format("Ready · %.1f tok/s · %.0f ms%s", tokS, modelMs, toolNote));
                    sendBtn.setEnabled(true);
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    addBubble("Error: " + e.getMessage(), false);
                    statusText.setText("Error");
                    sendBtn.setEnabled(true);
                });
            }
        });
    }

    private void resetChat() {
        chatContainer.removeAllViews();
        if (workerIn != null) {
            sendBtn.setEnabled(false);
            statusText.setText("Resetting 2K context...");
            executor.execute(() -> {
                try {
                    workerIn.write("RESET\n");
                    workerIn.flush();
                    workerOut.readLine();
                    runOnUiThread(() -> {
                        statusText.setText("Ready · 2K context cleared");
                        sendBtn.setEnabled(true);
                        addBubble("Chat context reset.", false);
                    });
                } catch (Exception e) {
                    if (workerProc != null) workerProc.destroy();
                    initWorker();
                }
            });
        } else {
            executor.execute(this::initWorker);
        }
    }

    private void addBubble(String text, boolean isUser) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(Color.parseColor("#F8FAFC"));
        tv.setTextSize(14);
        tv.setPadding(24, 18, 24, 18);
        tv.setBackgroundColor(Color.parseColor(isUser ? "#1D4ED8" : "#1E293B"));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.setMargins(isUser ? 64 : 0, 8, isUser ? 0 : 64, 8);
        tv.setLayoutParams(lp);
        chatContainer.addView(tv);
        scrollView.post(() -> scrollView.fullScroll(View.FOCUS_DOWN));
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (workerProc != null) workerProc.destroy();
        executor.shutdownNow();
    }
}
