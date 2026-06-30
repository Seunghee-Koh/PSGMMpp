import numpy as np


def tree_detection(seg_onehot, search_range = 2, base_count=0):
    center_dict, nearby_dict = get_center_nearby_dict(seg_onehot, search_range=search_range, base_count=base_count)
    connection_dict = get_connection_dict(center_dict, nearby_dict)

    return connection_dict #, number_of_branch, tree_length

def get_crop(input_3d_img, search_center, search_range=1):
    shape_of_input_3d_img = input_3d_img.shape

    x = search_center[0]
    y = search_center[1]
    z = search_center[2]

    x_s = np.clip(x-search_range, 0, shape_of_input_3d_img[0])
    x_e = np.clip(x+search_range+1, 0, shape_of_input_3d_img[0])
    y_s = np.clip(y-search_range, 0, shape_of_input_3d_img[1])
    y_e = np.clip(y+search_range+1, 0, shape_of_input_3d_img[1])
    z_s = np.clip(z-search_range, 0, shape_of_input_3d_img[2])
    z_e = np.clip(z+search_range+1, 0, shape_of_input_3d_img[2])

    #print("crop: x from "+str(x_s)+" to "+str(x_e)+"; y from "+str(y_s)+" to "+str(y_e)+"; z from "+str(z_s)+" to "+str(z_e), end="\r")

    crop_3d_img = input_3d_img[x_s:x_e,y_s:y_e,z_s:z_e]

    return crop_3d_img

# step 1 get the skeleton
def get_center_nearby_dict(skeleton, search_range = 10, base_count=1):

    skeleton = skeleton.astype(np.int32)

    center_dict = {}
    nearby_dict = {}

    center_locs = np.where(skeleton>0)
    # base_count = 1
    for i in range(len(center_locs[0])):
        center_dict[i+base_count]=[center_locs[0][i],center_locs[1][i],center_locs[2][i]]
        skeleton[center_locs[0][i],center_locs[1][i],center_locs[2][i]] = i+base_count

    for i in center_dict.keys():
        center_map_crop = get_crop(skeleton, center_dict[i], search_range)
        crop_img_vals = np.unique(center_map_crop).astype(np.int32)
        crop_img_vals = crop_img_vals[crop_img_vals!=0]
        crop_img_vals = crop_img_vals[crop_img_vals!=i]
        nearby_dict[i] = crop_img_vals

    return center_dict, nearby_dict

# step 2 get_connection_dict
def get_connection_dict(center_dict, nearby_dict):
    slice_idxs = list(center_dict.keys())
    slice_idxs.reverse()

    # init connection dict
    global connection_dict
    connection_dict = {}
    for slice_idx in slice_idxs:
        connection_dict[slice_idx] = {}
        connection_dict[slice_idx]["loc"] = center_dict[slice_idx]
        connection_dict[slice_idx]["before"] = []
        connection_dict[slice_idx]["next"] = []
        connection_dict[slice_idx]["is_bifurcation"] = False
        connection_dict[slice_idx]["number_of_next"] = 0
        connection_dict[slice_idx]["generation"] = 0
        connection_dict[slice_idx]["is_processed"] = False

    def find_connection(current_label, before_label):
        global connection_dict

        nearby_labels = nearby_dict[current_label]
        valid_next_labels = []
        dist_to_valid_labels = []
        processed_count = 0
        for nearby_label in nearby_labels:
            if connection_dict[nearby_label]["is_processed"]==False:
                valid_next_labels.append(nearby_label)
                dist_to_valid_labels.append(np.sum(((np.array(connection_dict[nearby_label]["loc"])-np.array(connection_dict[current_label]["loc"]))**2)))
            else:
                processed_count+=1

        if len(valid_next_labels)>0:
            valid_next_labels = np.array(valid_next_labels)
            dist_to_valid_labels = np.array(dist_to_valid_labels)
            sort_locs = np.argsort(dist_to_valid_labels)
            valid_next_labels = valid_next_labels[sort_locs]

        connection_dict[current_label]["before"].append(before_label)
        connection_dict[current_label]["is_processed"] = True



        if len(valid_next_labels)==0 or len(nearby_labels)==processed_count:
            return connection_dict
        else:
            for valid_next_label in valid_next_labels:
                if connection_dict[valid_next_label]["is_processed"]==False:
                    connection_dict[current_label]["next"].append(valid_next_label)
                    find_connection(valid_next_label, current_label)

    find_connection(current_label=slice_idxs[0], before_label=0)

    for item in connection_dict.keys():
        assert len(connection_dict[item]["before"])<=1, (item, connection_dict[item])
        connection_dict[item]["number_of_next"] = len(connection_dict[item]["next"])
        connection_dict[item]["is_bifurcation"] = (connection_dict[item]["number_of_next"]>1)


    def find_generation(current_label, generation):
        global connection_dict
        connection_dict[current_label]["generation"]=generation
        if connection_dict[current_label]["number_of_next"]>0:
            for next_label in connection_dict[current_label]["next"]:
                if connection_dict[current_label]["is_bifurcation"]:
                    find_generation(next_label, generation+1)
                else:
                    find_generation(next_label, generation)
        else:
            return connection_dict

    find_generation(current_label=slice_idxs[0], generation=0)

    return connection_dict



def normalize(loc, min, max):
    min = np.array(min)[np.newaxis]
    max = np.array(max)[np.newaxis]

    return (loc - min) / (max - min) - 0.5