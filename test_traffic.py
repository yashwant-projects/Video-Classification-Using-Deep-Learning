from hybrid_inference import analyze_video
import glob
import os

def test_all():
    vids = glob.glob('Dataset/Traffic/*.avi')
    bad = []
    for v in vids:
        try:
            res = analyze_video(v)
            if res.get('action_prediction') != 'Traffic':
                print(f"{os.path.basename(v)}: {res.get('action_prediction', 'ERROR')} ({res.get('action_confidence', 'N/A')})")
                bad.append((v, res))
        except Exception as e:
            print(f"{os.path.basename(v)}: EXCEPTION {e}")
            
    print("\n\nMISCLASSIFIED:")
    for b in bad:
        print(b)

if __name__ == "__main__":
    test_all()
