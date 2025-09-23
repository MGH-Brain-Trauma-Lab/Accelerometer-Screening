import argparse
import os
import pyedflib
import numpy as np
import time
from moviepy.editor import *
from datetime import datetime, timedelta
import xml.etree.ElementTree as ET
from pathlib import Path
import sys
import traceback
import moviepy.config as cfg
cfg.IMAGEMAGICK_BINARY = '/usr/bin/convert'

class TeeLogger:
    """
    A utility class that redirects stdout and stderr to both terminal and file.
    """
    def __init__(self, filename=None):
        if filename is None:
            # Generate default filename with timestamp if none provided
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'output_{timestamp}.log'
            
        self.terminal_stdout = sys.stdout
        self.terminal_stderr = sys.stderr
        self.log_file = open(filename, 'w', encoding='utf-8')
        
        sys.stdout = self
        sys.stderr = self  # Also redirect stderr to this logger

    def write(self, message):
        self.terminal_stdout.write(message)
        self.log_file.write(message)
        self.log_file.flush()  # Ensure immediate writing to file

    def flush(self):
        self.terminal_stdout.flush()
        self.log_file.flush()

    def __del__(self):
        sys.stdout = self.terminal_stdout
        sys.stderr = self.terminal_stderr
        self.log_file.close()

# Global lists to track errors and processing results
processing_errors = []
processing_results = {}
pig_edf_coverage = {}

def add_error(error_type, item_name, error_message, traceback_str=None):
    """Add an error to the global error tracking list"""
    error_info = {
        'type': error_type,
        'item': item_name,
        'message': error_message,
        'traceback': traceback_str
    }
    processing_errors.append(error_info)

def add_processing_result(pig_id, video_name, output_name, clip_count):
    """Track successful processing results"""
    if pig_id not in processing_results:
        processing_results[pig_id] = {'videos': [], 'total_clips': 0}
    
    processing_results[pig_id]['videos'].append({
        'video_name': video_name,
        'output_name': output_name,
        'clip_count': clip_count
    })
    processing_results[pig_id]['total_clips'] += clip_count

def analyze_edf_coverage(pig_id, edf_files):
    """Analyze EDF file coverage and store results"""
    coverage_info = []
    
    for edf_path in edf_files:
        try:
            with pyedflib.EdfReader(edf_path) as edf:
                start_time = datetime(edf.startdate_year, edf.startdate_month, edf.startdate_day,
                                    edf.starttime_hour, edf.starttime_minute, edf.starttime_second)
                duration = edf.file_duration
                end_time = start_time + timedelta(seconds=duration)
                
                coverage_info.append({
                    'file': Path(edf_path).name,
                    'start': start_time,
                    'end': end_time,
                    'duration': duration
                })
        except Exception as e:
            print(f"WARNING: Could not analyze EDF file {Path(edf_path).name}: {str(e)}")
    
    # Sort by start time
    coverage_info.sort(key=lambda x: x['start'])
    pig_edf_coverage[pig_id] = coverage_info

def format_duration(seconds):
    """Format duration in seconds to human readable format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remaining_seconds = int(seconds % 60)
    return f"{hours}h {minutes}m {remaining_seconds}s"

def generate_summary_file(output_dir):
    """Generate comprehensive summary.txt file"""
    summary_path = output_dir / "summary.txt"
    
    with open(summary_path, 'w') as f:
        f.write("ACCELEROMETER-SEIZURE SCREENER PROCESSING SUMMARY\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("=" * 65 + "\n\n")
        
        # Overall statistics
        total_pigs = len(processing_results) + len([e for e in processing_errors if e['type'] in ['Missing EDF Files', 'Pig Processing Error']])
        processed_pigs = len(processing_results)
        total_videos = sum(len(data['videos']) for data in processing_results.values())
        total_clips = sum(data['total_clips'] for data in processing_results.values())
        
        f.write("PROCESSING RESULTS:\n")
        f.write("-" * 23 + "\n")
        f.write(f"- Total pigs processed: {processed_pigs}/{total_pigs}\n")
        f.write(f"- Total videos processed: {total_videos}\n")
        f.write(f"- Total seizure candidate clips found: {total_clips}\n")
        f.write(f"- Total errors: {len(processing_errors)}\n\n")
        
        # Per-pig processing summary
        f.write("PIG PROCESSING SUMMARY:\n")
        f.write("-" * 23 + "\n")
        
        for pig_id, data in processing_results.items():
            f.write(f"Pig {pig_id}:\n")
            f.write(f"  Videos processed: {len(data['videos'])} (success)\n")
            f.write(f"  Total clips found: {data['total_clips']}\n")
            
            # EDF coverage information
            if pig_id in pig_edf_coverage:
                f.write("  EDF Coverage:\n")
                coverage = pig_edf_coverage[pig_id]
                total_duration = 0
                
                for i, edf_info in enumerate(coverage):
                    f.write(f"    {edf_info['file']}: {edf_info['start'].strftime('%Y-%m-%d %H:%M:%S')} to ")
                    f.write(f"{edf_info['end'].strftime('%Y-%m-%d %H:%M:%S')} ({format_duration(edf_info['duration'])})\n")
                    total_duration += edf_info['duration']
                
                # Check for continuity
                continuous = True
                gaps = []
                if len(coverage) > 1:
                    for i in range(len(coverage) - 1):
                        gap = (coverage[i+1]['start'] - coverage[i]['end']).total_seconds()
                        if abs(gap) > 1:  # Allow 1 second tolerance
                            continuous = False
                            gaps.append(abs(gap))
                
                f.write(f"    Total coverage: {format_duration(total_duration)}")
                if not continuous:
                    gap_str = ", ".join([format_duration(gap) for gap in gaps])
                    f.write(f" (non-continuous - gaps: {gap_str})")
                else:
                    f.write(" (continuous)")
                f.write("\n")
            
            f.write("\n")
        
        # Failed pigs
        failed_pigs = {}
        for error in processing_errors:
            if error['type'] in ['Missing EDF Files', 'Pig Processing Error']:
                pig_name = error['item']
                if pig_name not in failed_pigs:
                    failed_pigs[pig_name] = []
                failed_pigs[pig_name].append(error)
        
        for pig_name, errors in failed_pigs.items():
            f.write(f"Pig {pig_name}:\n")
            f.write("  Videos processed: 0 (failed)\n")
            f.write(f"  Error: {errors[0]['message']}\n\n")
        
        # Error details
        if processing_errors:
            f.write("ERROR DETAILS:\n")
            f.write("-" * 14 + "\n")
            for i, error in enumerate(processing_errors, 1):
                f.write(f"{i}. {error['type']}: {error['item']}\n")
                f.write(f"   Error: {error['message']}\n")
                if error['traceback']:
                    f.write(f"   Traceback: {error['traceback']}\n")
                f.write("\n")
        
        # Video processing details
        f.write("VIDEO PROCESSING DETAILS:\n")
        f.write("-" * 25 + "\n")
        for pig_id, data in processing_results.items():
            for video_info in data['videos']:
                f.write(f"{video_info['output_name']}: {video_info['clip_count']} seizure candidate clips found\n")

def print_error_summary():
    """Print summary of all errors encountered during processing"""
    if not processing_errors:
        print("\n" + "="*60)
        print("SUCCESS: All videos processed without errors!")
        print("="*60)
        return
    
    print("\n" + "="*60)
    print(f"PROCESSING COMPLETE: {len(processing_errors)} issue(s) encountered")
    print("NOTE: Trimming warnings can be ignored.")
    print("="*60)
    
    for i, error in enumerate(processing_errors, 1):
        print(f"\n{i}. {error['type']}: {error['item']}")
        print(f"   Error: {error['message']}")
        if error['traceback']:
            print(f"   Traceback: {error['traceback']}")
        print("-" * 50)

# ----------------------- Beginning of Rehan's code -----------------------

#reference https://docs.python.org/3/library/timeElapse.html#timeElapse.strptimeElapse
def clock_add(clocker, elapse_sec):
    startClock = time.strptime(clocker,"%H:%M:%S")
    timestamp = ( time.localtime( time.mktime(startClock) + elapse_sec )  )
    return( str(timestamp.tm_hour) + ":" + str(timestamp.tm_min) + ":" + str(timestamp.tm_sec) )

def videoEDF_difference(videoTime,edfTime):
    return (  time.mktime(time.strptime(videoTime,"%m/%d/%Y %H:%M:%S")) - time.mktime(time.strptime(edfTime,"%m/%d/%Y %H:%M:%S"))  )

# ----------------------- end of Rehan's code -----------------------

def activity_filtering(id, data, args):
    """Process all videos for a given pig ID with error handling"""
    inputdir, outputdir = args.experiment_foldername, args.output_foldername

    # If only one pig is desired, only run the function if it is that pig
    if args.pig_id:
        if id != args.pig_id:
            print(f"Pig {id} being skipped, user requested to only process pig {args.pig_id}")
            return
    
    if args.video_file:
        skip_pig = True
        for video_data in data['video_data']:
            videoPath = video_data['videoPath']
            if Path(args.video_file).name == Path(videoPath).name:
                skip_pig = False
        if skip_pig:
            print(f"Skipping pig {id}, as {Path(args.video_file).name} is not a video of this pig")
            return
        
    print(f"Now processing pig {id}")
    
    try:
        # Create simplified directory structure
        outputdir = Path(outputdir)
        pig_dir = outputdir / id
        pig_dir.mkdir(parents=True, exist_ok=True)

        accelerometerPaths = data['edf_files']
        
        # Analyze EDF coverage for this pig
        analyze_edf_coverage(id, accelerometerPaths)

        # Process each video for this pig
        video_success_count = 0
        video_total_count = len(data['video_data'])
        video_counter = 1  # Counter for numbering videos within pig folder
        
        for video_data in data['video_data']:
            try:
                result = filter_video(video_data, accelerometerPaths, pig_dir, args, video_counter)
                if result:
                    video_success_count += 1
                    video_counter += 1  # Only increment if video was successfully processed
            except Exception as e:
                video_name = Path(video_data['videoPath']).name
                error_msg = f"Failed to process video: {str(e)}"
                tb_str = traceback.format_exc()
                add_error("Video Processing Error", video_name, error_msg, tb_str)
                print(f"ERROR: Failed to process video {video_name}: {error_msg}")
                print(f"Continuing with next video...")
        
        print(f"Pig {id} processing completed: {video_success_count}/{video_total_count} videos processed successfully")
        
    except Exception as e:
        error_msg = f"Failed to process pig {id}: {str(e)}"
        tb_str = traceback.format_exc()
        add_error("Pig Processing Error", id, error_msg, tb_str)
        print(f"ERROR: {error_msg}")
        print(f"Skipping pig {id} and continuing with next pig...")

def filter_video(video_data, accelerometerPaths, pig_dir, args, video_number):
    """Process a single video with enhanced error handling"""
    videoPath = video_data['videoPath']
    xmlPath = video_data['xmlPath']
    video_startTime_dt = video_data['video_startTime']
    
    video_name = Path(videoPath).name
    pig_id = pig_dir.name
    
    print(f"  Starting video: {video_name}")

    # convert from datetime to a 24h string since Rehan's code uses strings
    video_startTime = video_startTime_dt.strftime('%-m/%-d/%Y %H:%M:%S')

    # only process video file if provided
    if args.video_file:
        if Path(args.video_file).name != Path(videoPath).name:
            print(f"    Skipping video: {video_name}, user only requested to process: {Path(args.video_file).name}")
            return False
    
    videoFile = None
    accelerometer = None
    
    try:
        # Load video file
        try:
            videoFile = VideoFileClip(videoPath)
        except Exception as e:
            raise Exception(f"Failed to load video file: {str(e)}")
        
        # Find overlapping EDF file and calculate processing window
        accelerometer = None
        edf_time_ranges = []
        video_endTime_dt = video_startTime_dt + timedelta(seconds=videoFile.duration)
        trimming_info = None
        effective_video_start_offset = 0
        effective_video_duration = videoFile.duration
        
        for accelerometerPath in accelerometerPaths:
            try:
                accel = pyedflib.EdfReader(accelerometerPath)
                edf_startTime = datetime(accel.startdate_year,
                                        accel.startdate_month, 
                                        accel.startdate_day,
                                        accel.starttime_hour,
                                        accel.starttime_minute,
                                        accel.starttime_second)
                edf_duration = accel.file_duration
                edf_endTime = edf_startTime + timedelta(seconds=edf_duration)
                
                # Store time range for diagnostics
                edf_time_ranges.append({
                    'file': Path(accelerometerPath).name,
                    'start': edf_startTime,
                    'end': edf_endTime
                })
                
                # Check for any overlap between video and EDF timeframes
                overlap_start = max(video_startTime_dt, edf_startTime)
                overlap_end = min(video_endTime_dt, edf_endTime)
                
                if overlap_start < overlap_end:  # There is overlap
                    accelerometer = accel
                    
                    # Calculate trimming information
                    trimmed_start_seconds = (overlap_start - video_startTime_dt).total_seconds()
                    trimmed_end_seconds = (video_endTime_dt - overlap_end).total_seconds()
                    
                    if trimmed_start_seconds > 0 or trimmed_end_seconds > 0:
                        # Video needs trimming
                        effective_video_start_offset = trimmed_start_seconds
                        effective_video_duration = (overlap_end - overlap_start).total_seconds()
                        
                        warning_msg = f"Video extends beyond EDF timeframe and will be trimmed:\n"
                        warning_msg += f"    Video: {video_name}\n"
                        warning_msg += f"    Original video: {video_startTime_dt} to {video_endTime_dt} (duration: {videoFile.duration:.1f}s)\n"
                        warning_msg += f"    EDF timeframe:  {edf_startTime} to {edf_endTime}\n"
                        warning_msg += f"    Processing:     {overlap_start} to {overlap_end} (duration: {effective_video_duration:.1f}s)\n"
                        
                        if trimmed_start_seconds > 0:
                            warning_msg += f"    Trimmed from start: {trimmed_start_seconds:.1f} seconds\n"
                        if trimmed_end_seconds > 0:
                            warning_msg += f"    Trimmed from end: {trimmed_end_seconds:.1f} seconds\n"
                        
                        print(f"    WARNING: Video trimmed to match EDF timeframe")
                        
                        # Store trimming info for error summary
                        trimming_info = {
                            'video_name': video_name,
                            'original_start': video_startTime_dt,
                            'original_end': video_endTime_dt,
                            'original_duration': videoFile.duration,
                            'processed_start': overlap_start,
                            'processed_end': overlap_end,
                            'processed_duration': effective_video_duration,
                            'trimmed_start': trimmed_start_seconds,
                            'trimmed_end': trimmed_end_seconds,
                            'edf_file': Path(accelerometerPath).name
                        }
                        
                        add_error("Video Trimming Warning", video_name, warning_msg.strip())
                    
                    break
                else:
                    accel.close()
            except Exception as e:
                print(f"    WARNING: Failed to read EDF file {Path(accelerometerPath).name}: {str(e)}")
                continue

        if accelerometer is None:
            # Create detailed error message with EDF time ranges
            error_details = f"Video has no overlap with any EDF file time window.\n"
            error_details += f"    Video timeframe: {video_startTime_dt} to {video_endTime_dt}\n"
            error_details += "    Available EDF time ranges:\n"
            for edf_info in edf_time_ranges:
                error_details += f"      {edf_info['file']}: {edf_info['start']} to {edf_info['end']}\n"
            error_details += "    Check if you have all necessary EDF files or if there's a recording time mismatch."
            raise Exception(error_details)

        # Get activity channel
        try:
            labels = accelerometer.getSignalLabels()
            activity_idxs = [idx for idx, label in enumerate(labels) if 'activity'.lower() in label.lower()]
            if not activity_idxs:
                raise Exception("No activity channel found - none of the channels are labeled with 'Activity'")
            ch = activity_idxs[0]
        except Exception as e:
            raise Exception(f"Failed to find activity channel: {str(e)}")

        # ----------------------- Beginning of Rehan's code (with error handling) -----------------------

        try:
            startClockTime = str(accelerometer.starttime_hour) + ":" + str(accelerometer.starttime_minute) + ":" + str(accelerometer.starttime_second)
            startClockDate = str(accelerometer.startdate_month) + "/" + str(accelerometer.startdate_day) + "/" + str(accelerometer.startdate_year)
            
            # Adjust video start time if trimming occurred
            if trimming_info:
                adjusted_video_start = trimming_info['processed_start'].strftime('%-m/%-d/%Y %H:%M:%S')
                videoEDFsync = int(videoEDF_difference(adjusted_video_start, startClockDate + " " + startClockTime))
            else:
                videoEDFsync = int(videoEDF_difference(video_startTime, startClockDate + " " + startClockTime))
        except Exception as e:
            raise Exception(f"Failed to calculate video-EDF synchronization: {str(e)}")

        clips = []
        clipstart = None
        clipend = None
        window = args.window_size
        forward_window = None
        backward_window = None

        try:
            # Use effective video duration for processing
            read_duration = int(effective_video_duration) - abs(min(0, videoEDFsync))
            x = accelerometer.readSignal(ch, max(0, videoEDFsync), read_duration)
            x = (x>400)
        except Exception as e:
            raise Exception(f"Failed to read accelerometer signal: {str(e)}")

        clip_count = 0

        if sum(x) == 0:
            trimming_note = ""
            if trimming_info:
                trimming_note = f" (processed {effective_video_duration:.1f}s of {trimming_info['original_duration']:.1f}s total)"
            print(f"  Processing video: {video_name} - found 0 candidate clips{trimming_note}")
        else:
            try:
                counter = 0
                
                startClockTime = "0:0:0"
                
                if videoEDFsync < 0:
                    startClockTime = clock_add(startClockTime,abs(videoEDFsync))
                
                index = 0
                while index < len(x):
                    if x[index]:

                        #clip start
                        backward_window = max (index-window, 0)
                        x[backward_window:index] = True

                        clipstart = clock_add(startClockTime,backward_window)

                        #if overlapping event, just use previous clip end time
                        if ( counter>1 and time.mktime(time.strptime(clipend,"%H:%M:%S")) > time.mktime(time.strptime(clipstart,"%H:%M:%S"))   ):
                            clipstart = str(clipend)

                        #clip end
                        forward_window = min ( index+window, len(x) )
                        x[index:forward_window] = True

                        #if consecutive event....join them to one event; if 2 windows apart, do not join them even though that will also technically be consecutive due to the backwindow
                        while forward_window != len(x) and x[forward_window]:
                            index += window
                            forward_window = min ( index+window, len(x) )
                            x[index:forward_window] = True
                            
                        clipend = clock_add(startClockTime,forward_window)

                        counter+=1
                        clip_count = counter
                        
                        # Create video clip with proper trimming
                        if trimming_info:
                            # Use trimmed video section
                            video_clip = videoFile.subclip(effective_video_start_offset + float(clipstart.split(':')[0])*3600 + float(clipstart.split(':')[1])*60 + float(clipstart.split(':')[2]),
                                                          effective_video_start_offset + float(clipend.split(':')[0])*3600 + float(clipend.split(':')[1])*60 + float(clipend.split(':')[2]))
                        else:
                            # Use normal video section
                            video_clip = videoFile.subclip(clipstart, clipend)
                        
                        clips.append(video_clip)
                        #jumped past window
                        index += (window-1)
                    index+=1

                trimming_note = ""
                if trimming_info:
                    trimming_note = f" (processed {effective_video_duration:.1f}s of {trimming_info['original_duration']:.1f}s total)"
                print(f"  Processing video: {video_name} - found {clip_count} candidate clips{trimming_note}")

                if clips:
                    try:
                        concatenate = concatenate_videoclips(clips)
                        # Original naming convention with numbering at the beginning
                        # Find the matching EDF file for this video
                        matching_edf_path = None
                        for accelerometerPath in accelerometerPaths:
                            if accelerometer is not None:
                                # Use the EDF file that we're actually using for processing
                                matching_edf_path = accelerometerPath
                                break
                        
                        if matching_edf_path is None:
                            matching_edf_path = accelerometerPaths[0]  # Fallback
                        
                        output_filename = f"{video_number}_seizure_candidates_{Path(matching_edf_path).stem}_{Path(videoPath).stem}.mp4"
                        if trimming_info:
                            output_filename = f"{video_number}_seizure_candidates_{Path(matching_edf_path).stem}_{Path(videoPath).stem}_trimmed.mp4"
                        output_path = pig_dir / output_filename
                        concatenate.write_videofile(str(output_path), verbose=False, logger=None)
                        print(f"  Finished video: {video_name} -> {output_filename}")
                        
                        # Record successful processing
                        add_processing_result(pig_id, video_name, output_filename, clip_count)
                        
                    except Exception as e:
                        raise Exception(f"Failed to create output video: {str(e)}")
                        
            except Exception as e:
                raise Exception(f"Failed during clip processing: {str(e)}")

        # ----------------------- end of Rehan's code (with error handling) -----------------------
        
        return True
        
    except Exception as e:
        # Re-raise the exception to be caught by the calling function
        raise e
    finally:
        # Clean up resources
        if videoFile:
            try:
                videoFile.close()
            except:
                pass
        if accelerometer:
            try:
                accelerometer.close()
            except:
                pass

def change_extension(path, ext):
    path = Path(path)
    ext_upper = path.with_suffix(ext.upper())
    ext_lower = path.with_suffix(ext.lower())
    if ext_upper.exists():
        new_path = ext_upper
    elif ext_lower.exists():
        new_path = ext_lower
    else:
        raise FileNotFoundError(f"Neither {ext_upper.name} nor {ext_lower.name} exists.")
    return new_path

def get_xml_metadata(videoPath):
    """Extract metadata from XML file with error handling"""
    try:
        xmlPath = change_extension(videoPath, '.XML')
        tree = ET.parse(xmlPath)
        root = tree.getroot()

        try:
            id = root.find('.//id').text
            xml_startTime = root.find('.//DSI_local_start_time').text
        except AttributeError:
            raise Exception("Failed to find required XML elements - check if 'id' and 'DSI_local_start_time' exist in XML file")

        parts = xml_startTime.split(':')

        video_startTime = datetime(2000 + int(parts[0][1:]), # year 
                    int(parts[1]) + 1,         # month
                    int(parts[2]),         # day
                    int(parts[3]),         # hour
                    int(parts[4]),         # minute
                    int(parts[5]))         # second
        
        return id, video_startTime, xmlPath
        
    except Exception as e:
        raise Exception(f"Failed to parse XML metadata for {Path(videoPath).name}: {str(e)}")

def main():
    parser = argparse.ArgumentParser(description='Processes experiment files')
    parser.add_argument('-e', '--experiment-foldername',
    type=str,
    help='Name of the experiment folder (include the path in the name)')
        
    args, _ = parser.parse_known_args()
    parser.add_argument('-o', '--output-foldername',
        type=str,
        default=f"{args.experiment_foldername}_processed",
        help='Name for the saved output file (include the path in the name)')
    
    parser.add_argument('-v', '--video-file',
        type=str,
        default=None,
        help='Video file if just one video processing is desired (include the path in the name)')
    
    parser.add_argument('-p', '--pig-id',
        type=str,
        default=None,
        help='Pig id if just one pig processing is desired. Must be the exact name. Ex: "99-036"')
    
    parser.add_argument('-w', '--window-size',
        type=int,
        default=10,
        help='Number of seconds to include before and after a high acceleration event')
    
    args = parser.parse_args()

    logger = TeeLogger(Path(args.output_foldername) / "program_output.log") # saves all of the following terminal output

    print("\n\nAccelerometer-Seizure Screener\nfrom Staley Lab @ MassGeneral\n-------------------------------\n\nauthors: Rehan Raiyyani and Marco Pretell\nlast updated: 11/15/24 with streamlining performed 2/14/25\nnote: only geared for bash shell + mp4 + 1Hz accelerometry\n")
    print("For advanced technical problems,\nplease contact Rehan Raiyyani (rraiyyani@mgh.harvard.edu) or Marco Pretell (mpretell@mgh.harvard.edu)\n")

    assumptions = '''Requirements:
    1) Every edf file is named <pig_id>.XXXX.edf
    2) Every xml and mp4 file have the same name except for the extension
    3) The xml has a <DSI_local_start_time> and <id> entry
    4) Files containing "seizure_candidates" will be ignored
    5) Xml start times align with video start times
    6) One of the channels contains the word 'Activity'.  This program will pick the first channel it finds (usually Activity Right though ordering is undefined)
    7) It is better to use --video-file (-v) without --pig-id (-p). If --pig-id is used in conjunction with --video-file, and that pig is not in the video, nothing will be processed
    8) For --output-foldername (-o) and --experiment-foldername (-e), and --video-file (-v) make sure to include the full path.
    '''
    print(assumptions)

    print("Arguments Passed to the python scripts:")
    print(f"\tExperiment folder: {args.experiment_foldername}")
    print(f"\tOutput folder: {args.output_foldername}")
    if args.video_file:
        print(f"\tVideo file: {args.video_file}")
    if args.pig_id:
        print(f"\tPig ID: {args.pig_id}")
    print(f"\tWindow size: {args.window_size} seconds\n")

    try:
        files = [os.path.join(args.experiment_foldername, f) for f in os.listdir(args.experiment_foldername)]

        edfSelect = [file for file in files if Path(file).suffix.lower() == ".edf" and file.rfind("._") == -1]
        videoSelect = [file for file in files if Path(file).suffix.lower() == ".mp4" and file.rfind("seizure_candidates") == -1 and file.rfind("._") == -1]

        assert files, "Uh Oh the folder you selected is empty"
        assert edfSelect, "Uh Oh there don't appear to be any edf files in the experiment folder provided"
        assert videoSelect, "Uh Oh there don't appear to be any mp4 files in the experiment folder provided"

        pigs_dict = {} 
        
        # Process video metadata with error handling
        for videoPath in videoSelect:
            try:
                id, video_startTime, xmlPath = get_xml_metadata(videoPath)
                edf_files = [f for f in edfSelect if id in Path(f).stem]
                if not edf_files:
                    error_msg = f"No EDF files found for pig {id}"
                    add_error("Missing EDF Files", Path(videoPath).name, error_msg)
                    print(f"WARNING: {error_msg} - skipping video {Path(videoPath).name}")
                    continue
                    
                if id not in pigs_dict:
                    pigs_dict[id] = {'edf_files': edf_files, 'video_data':[]}
                pigs_dict[id]['video_data'].append({'videoPath': videoPath, 'xmlPath': xmlPath, 'video_startTime': video_startTime})
                
            except Exception as e:
                error_msg = f"Failed to process metadata: {str(e)}"
                add_error("Metadata Processing Error", Path(videoPath).name, error_msg)
                print(f"ERROR: {error_msg} - skipping video {Path(videoPath).name}")
                continue

        if args.video_file and args.video_file not in videoSelect:
            print(f"ERROR: The video you are trying to process ({args.video_file}) could not be found in the experiment folder.")
            return
            
        if args.pig_id and args.pig_id not in pigs_dict.keys():
            print(f"ERROR: The pig you are trying to process ({args.pig_id}) could not be found in the experiment folder.")
            return
        
        if not pigs_dict:
            print("ERROR: No valid pig data found to process.")
            return
        
        print("Beginning to process the videos:")
        
        # Process each pig
        total_pigs = len(pigs_dict)
        processed_pigs = 0
        
        for id, data in pigs_dict.items():
            try:
                activity_filtering(id, data, args)
                processed_pigs += 1
            except Exception as e:
                error_msg = f"Unexpected error processing pig {id}: {str(e)}"
                add_error("Unexpected Pig Error", id, error_msg, traceback.format_exc())
                print(f"ERROR: {error_msg}")
        
        print(f"\nProcessing completed: {processed_pigs}/{total_pigs} pigs processed")
        
        # Generate summary file
        try:
            generate_summary_file(Path(args.output_foldername))
            print(f"Summary file generated: {Path(args.output_foldername) / 'summary.txt'}")
        except Exception as e:
            print(f"WARNING: Failed to generate summary file: {str(e)}")
        
    except Exception as e:
        print(f"CRITICAL ERROR: {str(e)}")
        add_error("Critical System Error", "Main Process", str(e), traceback.format_exc())
    
    finally:
        # Always print error summary at the end
        print_error_summary()

if __name__ == '__main__':
    main()