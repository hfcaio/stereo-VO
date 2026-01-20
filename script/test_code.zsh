
# Directories
LEFT_DIR="./dataset/sequences/00/image_0"
RIGHT_DIR="./dataset/sequences/00/image_1"
CALIB="./dataset/sequences/00/calib.txt"
GT="./dataset/poses/00.txt"

# Create results directory
mkdir -p results

# Run all combinations
for descriptor in SIFT ORB; do
    for method in procrustes pnp hybrid; do
        echo "\n=========================================="
        echo "Running: $descriptor + $method"
        echo "==========================================\n"
        
        # Output directory and files
        OUT_DIR="output/${descriptor}_${method}"
        TRAJ="${OUT_DIR}/trajectory.txt"
        EVAL_IMG="results/${descriptor}_${method}.png"
        
        # Run VO
        python script/stereo_vo.py \
            $LEFT_DIR $RIGHT_DIR $CALIB $OUT_DIR $descriptor $method
        
        # Run evaluation
        python script/eval_odometry_viz.py $TRAJ $GT $EVAL_IMG
        
    done
done

echo "\n✓ All experiments completed!"
echo "Results saved in: results/"