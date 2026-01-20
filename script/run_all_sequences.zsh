# Configuration
DESCRIPTOR="ORB"
METHOD="hybrid"
DATASET_DIR="./dataset"
OUTPUT_BASE="./output_all_sequences"
RESULTS_BASE="./results_all_sequences"

# Sequences with ground truth (00-10)
SEQUENCES=(00 01 02 03 04 05 06 07 08 09 10)

# Create base directories
mkdir -p "$OUTPUT_BASE"
mkdir -p "$RESULTS_BASE"

# Summary file
SUMMARY="$RESULTS_BASE/summary.txt"
echo "KITTI Sequences Evaluation - ORB + Hybrid" > "$SUMMARY"
echo "==========================================" >> "$SUMMARY"
echo "" >> "$SUMMARY"

# Run for each sequence
for seq in "${SEQUENCES[@]}"; do
    echo "\n=========================================="
    echo "Processing Sequence: $seq"
    echo "Descriptor: $DESCRIPTOR | Method: $METHOD"
    echo "==========================================\n"
    
    # Paths
    LEFT_DIR="$DATASET_DIR/sequences/$seq/image_0"
    RIGHT_DIR="$DATASET_DIR/sequences/$seq/image_1"
    CALIB="$DATASET_DIR/sequences/$seq/calib.txt"
    GT="$DATASET_DIR/poses/$seq.txt"
    
    OUT_DIR="$OUTPUT_BASE/seq_${seq}_${DESCRIPTOR}_${METHOD}"
    TRAJ="$OUT_DIR/trajectory.txt"
    EVAL_IMG="$RESULTS_BASE/seq_${seq}_${DESCRIPTOR}_${METHOD}.png"
    LOG_FILE="$RESULTS_BASE/seq_${seq}.log"
    
    # Check if directories exist
    if [[ ! -d "$LEFT_DIR" ]]; then
        echo "⚠ Sequence $seq images not found, skipping..."
        continue
    fi
    
    if [[ ! -f "$GT" ]]; then
        echo "⚠ Ground truth for sequence $seq not found, skipping..."
        continue
    fi
    
    # Run Visual Odometry
    echo "Running stereo_vo.py..."
    python script/stereo_vo.py \
        "$LEFT_DIR" "$RIGHT_DIR" "$CALIB" "$OUT_DIR" "$DESCRIPTOR" "$METHOD" \
        2>&1 | tee "$LOG_FILE"
    
    # Check if trajectory was generated
    if [[ ! -f "$TRAJ" ]]; then
        echo "✗ Failed to generate trajectory for sequence $seq"
        echo "Sequence $seq: FAILED" >> "$SUMMARY"
        continue
    fi
    
    # Run Evaluation
    echo "Running evaluation..."
    python script/eval_odometry_viz.py "$TRAJ" "$GT" "$EVAL_IMG" \
        2>&1 | tee -a "$LOG_FILE"
    
    # Extract key metrics and add to summary
    echo "\nSequence $seq:" >> "$SUMMARY"
    grep "Translation error:" "$LOG_FILE" | tail -1 >> "$SUMMARY"
    grep "Rotation error:" "$LOG_FILE" | tail -1 >> "$SUMMARY"
    grep "Processing time:" "$LOG_FILE" | tail -1 >> "$SUMMARY"
    echo "" >> "$SUMMARY"
    
    echo "✓ Sequence $seq completed"
    
done

echo "\n=========================================="
echo "✓ All sequences processed!"
echo "=========================================="
echo "\nResults saved in: $RESULTS_BASE/"
echo "Summary file: $SUMMARY"
echo "\nVisualization images:"
ls -1 "$RESULTS_BASE"/*.png 2>/dev/null || echo "  (none generated)"

# Display summary
echo "\n=========================================="
echo "SUMMARY"
echo "=========================================="
cat "$SUMMARY"
