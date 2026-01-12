import os
from utils import process_audio_file, save_audio_file, load_config
import argparse


def create_target_directories(target_dir: str, split_dirs: list = ["train", "val", "test"]):
    if not os.path.exists(target_dir):
        for dir_name in split_dirs:
            os.makedirs(os.path.join(target_dir, dir_name), exist_ok=True)
            

def prepare_dataset(original_clean_dirs: list, 
                    original_noisy_dirs: list, 
                    clean_target_dir: str, 
                    noisy_target_dir: str, 
                    val_speakers: list | None,
                    target_sr: int = 16000,
                    resampling_method: str = "sinc_interp_kaiser",
                    lowpass_filter_width: int = 128):
    
    for clean_dir, noisy_dir in zip(original_clean_dirs, original_noisy_dirs):
        if not os.path.exists(clean_dir):
            raise FileNotFoundError(f"Dataset folders not found: {clean_dir}")
        if not os.path.exists(noisy_dir):
            raise FileNotFoundError(f"Dataset folders not found: {noisy_dir}")
        
    for original_clean_dir, original_noisy_dir in zip(original_clean_dirs, original_noisy_dirs):
        
        if "train" in original_clean_dir:
            current_target = "train"
            print("Processing training set...\n")
        elif "test" in original_clean_dir:
            current_target = "test"
            print("Processing test set...\n")
        else:
            raise ValueError(f"Unknown dataset type in folder name: {original_clean_dir}")
        
        target_clean_path = os.path.join(clean_target_dir, current_target)
        target_noisy_path = os.path.join(noisy_target_dir, current_target)
        
        file_list = os.listdir(os.path.join(original_clean_dir))
        
        if len(file_list) == 0:
            continue
        
        current_speaker = ""
        for file_name in file_list:
            if file_name.split(".")[-1] != "txt":
                print("Skipping non-txt file:", file_name)
                continue
            
            speaker_id = file_name.split("_")[0]
            if current_speaker != speaker_id:
                current_speaker = speaker_id
                print(f"Processing speaker: {current_speaker}\n")

            clean_file_path = os.path.join(original_clean_dir, file_name)
            noisy_file_path = os.path.join(original_noisy_dir, file_name)
            
            # reads and downsamples to target sampling rate
            clean_audio, _ = process_audio_file(clean_file_path, target_sr, resampling_method, lowpass_filter_width)
            noisy_audio, _ = process_audio_file(noisy_file_path, target_sr, resampling_method, lowpass_filter_width)
            
            if val_speakers and speaker_id in val_speakers:
                save_audio_file(os.path.join(clean_target_dir, "val", file_name), clean_audio, sr=target_sr)
                save_audio_file(os.path.join(noisy_target_dir, "val", file_name), noisy_audio, sr=target_sr)
            else:
                save_audio_file(os.path.join(target_clean_path, file_name), clean_audio, sr=target_sr)
                save_audio_file(os.path.join(target_noisy_path, file_name), noisy_audio, sr=target_sr)
    return


def prepare_transcriptions(original_transcription_dirs: list, 
                           target_transcription_dir: str = "transcriptions",
                           val_speakers: list | None = None):
    
    for transcription_dir in original_transcription_dirs:
        if not os.path.exists(transcription_dir):
            raise FileNotFoundError(f"Transcription folders not found: {transcription_dir}")
    
    for current_transcription_dir in original_transcription_dirs:
        
        if "train" in current_transcription_dir:
            current_target = "train"
            print("Processing training set transcriptions...\n")
        elif "test" in current_transcription_dir:
            current_target = "test"
            print("Processing test set transcriptions...\n")
        else:
            raise ValueError(f"Unknown transcription type in folder name: {current_transcription_dir}")
        
        target_transcription_path = os.path.join(target_transcription_dir, current_target)
        
        file_list = os.listdir(os.path.join(current_transcription_dir))
        
        if len(file_list) == 0:
            continue
        
        current_speaker = ""
        for file_name in file_list:
            
            if file_name.split(".")[-1] != "txt":
                print("Skipping non-txt file:", file_name)
                continue
            
            speaker_id = file_name.split("_")[0]
            if current_speaker != speaker_id:
                current_speaker = speaker_id
                print(f"Processing speaker: {current_speaker}\n")
            
            src_file_path = os.path.join(current_transcription_dir, file_name)
            
            if val_speakers and speaker_id in val_speakers:
                dest_file_path = os.path.join(target_transcription_dir, "val", file_name)
            else:
                dest_file_path = os.path.join(target_transcription_path, file_name)
            
            os.rename(src_file_path, dest_file_path)     
    pass

def main():
    
    parser = argparse.ArgumentParser(
        description="Prepare speech dataset, speech transcriptions, or both."
    )
    
    parser.add_argument(
        "--config",
        required=True,
        help="Path to the configuration file (YAML or JSON)."
    )
    
    parser.add_argument(
        "--run",
        choices=["dataset", "transcription", "both"],
        required=True,
        default=None,
        help="Choose which function(s) to run"
    )
    
    args = parser.parse_args()
    
    # __ Load configuration file__
    config = load_config(args.config)
    
    # Directories from config file
    clean_data_dirs = config["clean_data_dirs"]
    noisy_data_dirs = config["noisy_data_dirs"]
    transcription_dirs = config["transcription_dirs"]
    
    target_clean_dir = config.get("target_clean_dir", "data/clean")
    target_noisy_dir = config.get("target_noisy_dir", "data/noisy")
    target_transcription_dir = config.get("target_transcription_dir", "transcriptions")
    datasplit_dirs = ["train", "val", "test"]
    
    # validation speakers list
    val_speakers_list = config.get("validation_speakers", None)
    
    audio_config = config.get("audio", {})
    
    target_sr = audio_config.get("target_sr", 16000)
    resampling_method = audio_config.get("resampling_method", "sinc_interp_kaiser")
    lowpass_filter_width = audio_config.get("lowpass_filter_width", 128)
    
    # Because no information is given about the speakers, the validation set is created manually.
    # Below is a dictionary with speaker IDs for the validation set.    
    """
    validation_speakers = {"male_28": ["p279", "p227"], 
                           "female_28": ["p282", "p277"], 
                           "male_scottish_56": ["p241", "p247"], 
                           "female_scottish_56": ["p249", "p264"],
                           "male_american_56": ["p363", "p347"],
                           "female_american_56": ["p361", "p351"]}
    
    val_speakers_list = sum(validation_speakers.values(), [])
    """
    
    if args.run == "dataset":
        create_target_directories(target_clean_dir, datasplit_dirs)
        create_target_directories(target_noisy_dir, datasplit_dirs)
        prepare_dataset(clean_data_dirs, noisy_data_dirs, target_clean_dir, target_noisy_dir, val_speakers_list,
                        target_sr, resampling_method, lowpass_filter_width)
        
    elif args.run == "transcription":
        create_target_directories(target_transcription_dir, datasplit_dirs)
        prepare_transcriptions(transcription_dirs, target_transcription_dir, val_speakers_list)
        
    elif args.run == "both":
        create_target_directories(target_clean_dir, datasplit_dirs)
        create_target_directories(target_noisy_dir, datasplit_dirs)
        create_target_directories(target_transcription_dir, datasplit_dirs)
        
        prepare_dataset(clean_data_dirs, noisy_data_dirs, target_clean_dir, target_noisy_dir, val_speakers_list,
                        target_sr, resampling_method, lowpass_filter_width)
        prepare_transcriptions(transcription_dirs, target_transcription_dir, val_speakers_list)
    
    else:
        raise ValueError("No function selected to run. Use --run to select one of the options: dataset, transcription, both.")


if __name__ == "__main__":
    main()
