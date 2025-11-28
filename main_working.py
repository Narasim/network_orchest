from openai import OpenAI
from typing import List
import os
import getpass
import tempfile
import torch
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain 
import transformers
import pandas as pd
import numpy as np
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated, List
import operator
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain.text_splitter import RecursiveCharacterTextSplitter
import nest_asyncio
import pprint
from langchain_community.graphs.index_creator import GraphIndexCreator
from langchain.chains import GraphQAChain
import networkx as nx
import matplotlib.pyplot as plt
from IPython.display import SVG
from langchain_core.tools import StructuredTool
import json
import pyngrok
import streamlit as st
# import gradio as gr
import sqlite3
import datetime
import uuid
import random
import itertools as it
from create_graph import create_network_graph
from dotenv import load_dotenv
import streamlit as st
from langchain.chat_models import init_chat_model
from display_map_graph_india import draw_multigraph_india_only, draw_multigraph_on_map, draw_path_multigraph_on_map


load_dotenv()
# random.seed(13)
random.seed(42)

# Building a graph

# city_nodes = ['Hyderabad', 'Chennai', 'Bangalore', 'Amaravathi', 'Pune', 'Mumbai', 'Delhi', 'Punjab', 'Kolkata', 'Jammu', 'Gujarat', 'Patna']
# city_nodes = ['Hyderabad', 'Chennai', 'Bangalore', 'Amaravathi', 'Mumbai', 'Delhi', 'Chandigarh ', 'Kolkata', 'Jammu', 'Gandhinagar', 'Bhubaneswar', 'Patna', 'Bhopal']
city_nodes = ['Hyderabad', 'Bangalore', 'Mumbai', 'Delhi', 'Kolkata', 'Jammu', 'Gandhinagar', 'Bhubaneswar', 'Patna', 'Bhopal']

city_coordinates = {
    'Hyderabad': (17.385044, 78.486671),
    # 'Chennai': (13.0827, 80.2707),
    'Bangalore': (12.9716, 77.5946),
    # 'Amaravathi': (16.5408, 80.5154),
    'Mumbai': (19.0760, 72.8777),
    'Delhi': (28.6139, 77.2090),
    # 'Chandigarh': (30.7333, 76.7794),
    'Kolkata': (22.5726, 88.3639),
    'Jammu': (32.7266, 74.8570),
    "Kolkata": (22.5726, 88.3639),
    "Gandhinagar": (23.2156, 72.6369),
    "Bhubaneswar": (20.2961, 85.8245),
    "Patna": (25.5941, 85.1376),
    "Bhopal": (23.2599, 77.4126),
}



network_graph = create_network_graph(city_nodes)

langlonggraph = nx.MultiGraph()

# Add nodes with position info
for city in network_graph.nodes():
    clean_city = city.strip()
    if clean_city in city_coordinates:
        lat, lon = city_coordinates[clean_city]
        langlonggraph.add_node(city, pos=(lon, lat))  # Keep original node name, use clean name for lookup
    else:
        print(f"Warning: Coordinates not found for city: {city}")

# Add all edges with their attributes
for u, v, data in network_graph.edges(data=True):
    langlonggraph.add_edge(u, v, **data)






# st.title('Autonomous Network Operations')
# col_title1, col_title2, col_title3 = st.columns([1, 10, 1])
# with col_title2:
st.title("Autonomous Network Operations")

# col_subtitle1, col_subtitle2, col_subtitle3 = st.columns([1, 4, 1])
# with col_subtitle2:
st.subheader("Multi-Agent Orchestration & Assurance for MPLS/SR Networks")
    
# st.text(network_graph)

# llm = init_chat_model("gemini-2.0-flash", model_provider="google_genai")
llm = init_chat_model("gpt-4o-mini", model_provider="openai", temperature=0.1)
# fig = draw_multigraph_on_map(langlonggraph)
fig = draw_multigraph_india_only(langlonggraph)
st.plotly_chart(fig)


def get_shortest_path(network_graph, source_name:str, destination_name:str):
    """
    Calculates the shortest path between two nodes in a graph.

    This function utilizes the `networkx.shortest_path` function to find the
    shortest path between a source node and a destination node within a given graph.

    :param network_graph: The graph to work with in. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param source_name: The name of the source node from which the shortest path begins.
    :type source_name: str

    :param destination_name: The name of the destination node where the shortest path ends.
    :type destination_name: str

    :raises NetworkXNoPath: If there is no path between the source and destination nodes.
    :raises NodeNotFound: If either the source or destination node is not found in the graph.

    :returns: A list of node names representing the nodes in the shortest path,
              starting from the source node and ending at the destination node.
    :rtype: List[str]
    """
    distance_graph = nx.MultiGraph()
    for i in network_graph.edges:
        if(i[2] == 0):
            a_node = i[0]
            z_node = i[1]
            distance_graph.add_nodes_from([a_node,z_node])
            distance_graph.add_edges_from([(a_node,z_node,{'distance':network_graph[a_node][z_node][i[2]]['distance']})])
    
    return f"The shortest path between {source_name} and {destination_name} is {nx.shortest_path(distance_graph, source_name, destination_name, weight = 'distance')}"


async def aget_shortest_path(network_graph, source_name, destination_name):
    """
    Calculates the shortest path between two nodes in a graph.

    This function utilizes the `networkx.shortest_path` function to find the
    shortest path between a source node and a destination node within a given graph.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param source_name: The name of the source node from which the shortest path begins.
    :type source_name: str

    :param destination_name: The name of the destination node where the shortest path ends.
    :type destination_name: str

    :raises NetworkXNoPath: If there is no path between the source and destination nodes.
    :raises NodeNotFound: If either the source or destination node is not found in the graph.

    :returns: A list of node names representing the nodes in the shortest path,
              starting from the source node and ending at the destination node.
    :rtype: List[str]
    """
    distance_graph = nx.MultiGraph()
    for i in network_graph.edges:
        if(i[2] == 0):
            a_node = i[0]
            z_node = i[1]
            distance_graph.add_nodes_from([a_node,z_node])
            distance_graph.add_edges_from([(a_node,z_node,{'distance':network_graph[a_node][z_node][i[2]]['distance']})])
    return f"The shortest path between {source_name} and {destination_name} is {nx.shortest_path(distance_graph, source_name, destination_name, weight = 'distance')}"
    


get_shortest_path = StructuredTool.from_function(func=get_shortest_path, coroutine=aget_shortest_path)


def get_path_distance(network_graph, path_nodes_list:List):
    """
    Calculates the total distance of a path in a graph, given a list of nodes that define the path.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param path_nodes_list: List of nodes for which the path distance needs to be calculated.
    :type List (A Python list)

    :raises NetworkXNoPath: If there is no path between the source and destination nodes.
    :raises NodeNotFound: If either the source or destination node is not found in the graph.

    :returns: The total calculated distance
    :rtype: int (A whole number).
    """
    distance_graph = nx.MultiGraph()
    for i in network_graph.edges:
        if(i[2] == 0):
            a_node = i[0]
            z_node = i[1]
            distance_graph.add_nodes_from([a_node,z_node])
            distance_graph.add_edges_from([(a_node,z_node,{'distance':network_graph[a_node][z_node][i[2]]['distance']})])
            
    distance = 0
    for i in range(len(path_nodes_list)-1):
        distance += distance_graph[path_nodes_list[i]][path_nodes_list[i+1]][0]['distance']
    return f"The distance of the path {path_nodes_list} is {distance}"


async def aget_path_distance(network_graph, path_nodes_list:List):
    """
    Calculates the total distance of a path in a graph, given a list of nodes that define the path.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param path_nodes_list: List of nodes for which the path distance needs to be calculated.
    :type List (A Python list)

    :raises NetworkXNoPath: If there is no path between the source and destination nodes.
    :raises NodeNotFound: If either the source or destination node is not found in the graph.

    :returns: The total calculated distance
    :rtype: int (A whole number).
    """

    distance_graph = nx.MultiGraph()
    for i in network_graph.edges:
        if(i[2] == 0):
            a_node = i[0]
            z_node = i[1]
            distance_graph.add_nodes_from([a_node,z_node])
            distance_graph.add_edges_from([(a_node,z_node,{'distance':network_graph[a_node][z_node][i[2]]['distance']})])
            
    distance = 0
    for i in range(len(path_nodes_list)-1):
        distance += distance_graph[path_nodes_list[i]][path_nodes_list[i+1]][0]['distance']
    return f"The distance of the path {path_nodes_list} is {distance}"


get_path_distance = StructuredTool.from_function(func=get_path_distance, coroutine=aget_path_distance)



def find_all_simple_paths(network_graph, source_name:str, destination_name:str):
    """
    Returns all simple paths from source to destination in the given network graph.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param source_name: The name of the source node from which the shortest path begins.
    :type source_name: str

    :param destination_name: The name of the destination node where the shortest path ends.
    :type destination_name: str

    :returns: list of all simple paths from source to destination
    :rtype: List
    """
    distance_graph = nx.MultiGraph()
    for i in network_graph.edges:
        if(i[2] == 0):
            a_node = i[0]
            z_node = i[1]
            distance_graph.add_nodes_from([a_node,z_node])
            distance_graph.add_edges_from([(a_node,z_node,{'distance':network_graph[a_node][z_node][i[2]]['distance']})])
            
    all_simple_paths = [path for path in nx.all_simple_paths(distance_graph, source=source_name, target=destination_name)]
        
    return f"All simple routes between {source_name} and {destination_name} are {all_simple_paths}"


async def afind_all_simple_paths(network_graph, source_name:str, destination_name:str):
    """
    Returns all simple paths from source to destination in the given network graph.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param source_name: The name of the source node from which the shortest path begins.
    :type source_name: str

    :param destination_name: The name of the destination node where the shortest path ends.
    :type destination_name: str

    :returns: list of all simple paths from source to destination
    :rtype: List
    """
    distance_graph = nx.MultiGraph()
    for i in network_graph.edges:
        if(i[2] == 0):
            a_node = i[0]
            z_node = i[1]
            distance_graph.add_nodes_from([a_node,z_node])
            distance_graph.add_edges_from([(a_node,z_node,{'distance':network_graph[a_node][z_node][i[2]]['distance']})])
            
    all_simple_paths = [path for path in nx.all_simple_paths(distance_graph, source=source_name, target=destination_name)]
        
    return f"All simple routes between {source_name} and {destination_name} are {all_simple_paths}"


find_all_simple_paths = StructuredTool.from_function(func=find_all_simple_paths, coroutine=afind_all_simple_paths)



def check_paths_feasibility(network_graph, all_simple_paths, requested_bandwidth, requested_latency, requested_jitter):
    """
    Given a full graph's adjacency matrix and a path to check for feasibility, 
    the function returns the feasible path if the path is feasible otherwise returns False.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param all_simple_paths: The list of paths from source node to the destination node.
    :rtype: List

    :param requested_bandwidth: The requested amount of bandwidth.
    :rtype: int

    :param requested_latency: The requested Latency.
    :rtype: int

    :param requested_jitter: The requested Jitter.
    :rtype: int

    :returns: list of all simple paths from source to destination that are feasible
    :rtype: List(List)
    """
    network_graph_adjacency_matrix = network_graph.adj
    feasible_paths = []
    for path in all_simple_paths:
        path_feasibility = []
        for i in range(len(path)-1):
            links_feasibility = []
            for j in range(len(network_graph_adjacency_matrix[path[i]][path[i+1]])):
                if(network_graph_adjacency_matrix[path[i]][path[i+1]][j]['available_bandwidth'] < requested_bandwidth or 
                  network_graph_adjacency_matrix[path[i]][path[i+1]][j]['latency'] < requested_latency or
                  network_graph_adjacency_matrix[path[i]][path[i+1]][0]['jitter'] < requested_jitter):
                    links_feasibility.append(False)
                else:
                    links_feasibility.append(True)
            if(all(links_feasibility)):
                path_feasibility.append(True)
            else:
                path_feasibility.append(False)
        if(all(path_feasibility)):
            feasible_paths.append(path)
                
    return f"All feasible paths among all simple paths with bandwith {requested_bandwidth}, latency {requested_latency}, and jitter {requested_jitter} are {feasible_paths}."


async def acheck_paths_feasibility(network_graph, all_simple_paths, requested_bandwidth, requested_latency, requested_jitter):
    """
    Given a full graph's adjacency matrix and a path to check for feasibility, 
    the function returns the feasible path if the path is feasible otherwise returns False.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param all_simple_paths: The list of paths from source node to the destination node.
    :rtype: List

    :param requested_bandwidth: The requested amount of bandwidth.
    :rtype: int

    :param requested_latency: The requested Latency.
    :rtype: int

    :param requested_jitter: The requested Jitter.
    :rtype: int

    :returns: list of all simple paths from source to destination that are feasible
    :rtype: List(List)
    """
    network_graph_adjacency_matrix = network_graph.adj
    feasible_paths = []
    for path in all_simple_paths:
        path_feasibility = []
        for i in range(len(path)-1):
            links_feasibility = []
            for j in range(len(network_graph_adjacency_matrix[path[i]][path[i+1]])):
                if(network_graph_adjacency_matrix[path[i]][path[i+1]][j]['available_bandwidth'] < requested_bandwidth or 
                  network_graph_adjacency_matrix[path[i]][path[i+1]][j]['latency'] < requested_latency or
                  network_graph_adjacency_matrix[path[i]][path[i+1]][0]['jitter'] < requested_jitter):
                    links_feasibility.append(False)
                else:
                    links_feasibility.append(True)
            if(all(links_feasibility)):
                path_feasibility.append(True)
            else:
                path_feasibility.append(False)
        if(all(path_feasibility)):
            feasible_paths.append(path)
                
    return f"All feasible paths among all simple paths with bandwith {requested_bandwidth}, latency {requested_latency}, and jitter {requested_jitter} are {feasible_paths}."



check_paths_feasibility = StructuredTool.from_function(func=check_paths_feasibility, coroutine=acheck_paths_feasibility)



def feasibile_paths_with_limited_hops(feasible_paths, hop_count):
    """
    Given a list of feasible paths 
    the function returns the feasible paths with number of hops less than the given hop count.

    :param all_feasible_paths: The list of feasible paths.
    :rtype: List

    :param hop_count: The requested hop count.
    :rtype: int

    :returns: list of all feasible paths from source to destination with hops less than the given hop count.
    :rtype: List
    """
    
    limited_hop_feasible_paths = []
    for path in feasible_paths:
        if(len(path) <= hop_count+1):
            limited_hop_feasible_paths.append(path)

    return f"All feasible paths with hops less than {hop_count} are: {limited_hop_feasible_paths}."


async def afeasibile_paths_with_limited_hops(feasible_paths, hop_count):
    """
    Given a list of feasible paths 
    the function returns the feasible paths with number of hops less than the given hop count.

    :param all_feasible_paths: The list of feasible paths.
    :rtype: List

    :param hop_count: The requested hop count.
    :rtype: int

    :returns: list of all feasible paths from source to destination with hops less than the given hop count.
    :rtype: List
    """
    
    limited_hop_feasible_paths = []
    for path in feasible_paths:
        if(len(path) <= hop_count+1):
            limited_hop_feasible_paths.append(path)

    return f"All feasible paths with hops less than {hop_count} are: {limited_hop_feasible_paths}."


feasibile_paths_with_limited_hops = StructuredTool.from_function(func=feasibile_paths_with_limited_hops, coroutine=afeasibile_paths_with_limited_hops)


def get_permission_for_resource_allocation():
    """
    The tool gets users' permission whether to allocate resources or not.
    The too also authenticates user for resource allocation

    :returns: User's ID and also his response on successfull authentication otherwise failure message.
    :rtype: Str
    """
    st.markdown("### Your input is required for the resource allocation, pls check your terminal")
    human_response = input("Please enter 'yes' or 'no': ").strip().lower()
    while human_response not in ['yes', 'no']:
        print("Invalid input. Please enter 'yes' or 'no'.")
        human_response = input("Please enter 'yes' or 'no': ").strip().lower()
    

    
    if(human_response == 'yes'):
        attempts = 0
        print('You have not more than two attempts')
        while(attempts<2):
            user_id = input("Please enter user id: ")
            user_password = input("Please enter the password: ")
            if(user_id == 'u_1' and user_password == '12345' or user_id == 'u_2' and user_password == '12345'):
                return f"The user ID is '{user_id}' and user's response is {human_response}"
            else:
                print('Wrong Userid or password, pls try one more time')
                attempts += 1
    else:
         return f"The user's response is {human_response}, resources are not going to be allocated."
        
    return f"Wrong user ID and password is wrong, resources are not going to be allocated"


async def aget_permission_for_resource_allocation():
    """
    The tool gets users' permission whether to allocate resources or not.
    The too also authenticates user for resource allocation

    :returns: User's ID and also his response on successfull authentication otherwise failure message.
    :rtype: Str
    """
    st.markdown("### Your input is required for the resource allocation, pls check your terminal")
    human_response = input("Please enter 'yes' or 'no': ").strip().lower()
    while human_response not in ['yes', 'no']:
        print("Invalid input. Please enter 'yes' or 'no'.")
        human_response = input("Please enter 'yes' or 'no': ").strip().lower()
    attempts = 0
    
    
    if(human_response == 'yes'):
        print('You have not more than two attempts')
        while(attempts<2):
            user_name = input("Please enter user name: ")
            user_password = input("Please enter the password: ")
            if(user_name == 'u_1' and user_password == '12345' or user_name == 'u_2' and user_password == '12345'):
                return f"The user's name is '{user_name}' and user's response is {human_response}"
            else:
                print('Wrong Username or password, pls try one more time')
                attempts += 1
    else:
         return f"The users' response is {human_response}, resources are not going to be allocated."
        
    return f"Wrong user name and password is wrong, resources are not going to be allocated"



get_permission_for_resource_allocation = StructuredTool.from_function(func=get_permission_for_resource_allocation, coroutine=aget_permission_for_resource_allocation)


def allocate_resources(network_graph, source_name, destination_name, best_feasible_path, requested_bandwidth, requested_latency, requested_jitter, conn, user_id):
    """
    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param source_name: The name of the source node from which the shortest path begins.
    :type source_name: str

    :param destination_name: The name of the destination node where the shortest path ends.
    :type destination_name: str

    :param best_feasible_path: Best feasible path from source node to the destination node.
    :rtype: List

    :param requested_bandwidth: The requested amount of bandwidth.
    :rtype: int

    :param requested_latency: The requested Latency.
    :rtype: int

    :param requested_jitter: The requested Jitter.
    :rtype: int

    :param conn: Connection to the SQLite Database
    :rtype: sqlite3.Connection

    :param user_id: The user ID to whom the resources are to be allocated
    :rtype: Str

    :returns: network_graph, NetworkX graph object
    :rtype: networkx.Graph
    """
    network_graph_adjacency_matrix =  network_graph.adj
    all_chosen_links = []
    for i in range(len(best_feasible_path)-1):
        for k in range(len(network_graph_adjacency_matrix[best_feasible_path[i]][best_feasible_path[i+1]])):
            if(network_graph_adjacency_matrix[best_feasible_path[i]][best_feasible_path[i+1]][k]['available_bandwidth'] >= requested_bandwidth and \
               network_graph_adjacency_matrix[best_feasible_path[i]][best_feasible_path[i+1]][k]['latency'] >= requested_latency and \
               network_graph_adjacency_matrix[best_feasible_path[i]][best_feasible_path[i+1]][k]['jitter'] >= requested_jitter):
                all_chosen_links.append((best_feasible_path[i], best_feasible_path[i+1], k))
                break

    for i in all_chosen_links:
        network_graph.edges[i]['available_bandwidth'] -= requested_bandwidth

    allocation_id = uuid.uuid4()
    timestamp = datetime.datetime.now().isoformat()
    status = 'Allocated'

    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO allocations (allocation_id, user_id, source_name, destination_name, bandwidth, latency, jitter, allocation_timestamp, status)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (str(allocation_id), user_id, source_name, destination_name, requested_bandwidth, requested_latency, requested_jitter, timestamp, status))

    edge_order = 1
    for edge in all_chosen_links: # Assuming path_edges is a list of (u, v, key) tuples from NetworkX
        u, v, key = edge
        cursor.execute("""
            INSERT INTO allocation_paths (allocation_id, edge_order, source_name, destination_name, edge_key, allocation_timestamp, status)
             VALUES (?, ?, ?, ?, ?, ?,?)
        """, (str(allocation_id), edge_order, u, v, str(key), timestamp, status)) # Convert key to string if needed
        edge_order += 1

    conn.commit()
    st.text(f"Bandwidth allocated with path and recorded. Allocation ID: {allocation_id}")
                
    return network_graph


async def aallocate_resources(network_graph, source_name, destination_name, best_feasible_path, requested_bandwidth, requested_latency, requested_jitter, conn, user_id):
    """
    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param source_name: The name of the source node from which the shortest path begins.
    :type source_name: str

    :param destination_name: The name of the destination node where the shortest path ends.
    :type destination_name: str

    :param best_feasible_path: Best feasible path from source node to the destination node.
    :rtype: List

    :param requested_bandwidth: The requested amount of bandwidth.
    :rtype: int

    :param requested_latency: The requested Latency.
    :rtype: int

    :param requested_jitter: The requested Jitter.
    :rtype: int

    :param conn: Connection to the SQLite Database
    :rtype: sqlite3.Connection

    :param user_id: The user ID to whom the resources are to be allocated
    :rtype: Str

    :returns: network_graph, NetworkX graph object
    :rtype: networkx.Graph
    """
    network_graph_adjacency_matrix =  network_graph.adj
    all_chosen_links = []
    for i in range(len(best_feasible_path)-1):
        for k in range(len(network_graph_adjacency_matrix[best_feasible_path[i]][best_feasible_path[i+1]])):
            if(network_graph_adjacency_matrix[best_feasible_path[i]][best_feasible_path[i+1]][k]['available_bandwidth'] >= requested_bandwidth and \
               network_graph_adjacency_matrix[best_feasible_path[i]][best_feasible_path[i+1]][k]['latency'] >= requested_latency and \
               network_graph_adjacency_matrix[best_feasible_path[i]][best_feasible_path[i+1]][k]['jitter'] >= requested_jitter):
                all_chosen_links.append((best_feasible_path[i], best_feasible_path[i+1], k))
                break

    for i in all_chosen_links:
        network_graph.edges[i]['available_bandwidth'] -= requested_bandwidth

    allocation_id = uuid.uuid4()
    timestamp = datetime.datetime.now().isoformat()
    status = 'Allocated'

    cursor = conn.cursor()

    cursor.execute("""
    INSERT INTO allocations (allocation_id, user_id, source_name, destination_name, bandwidth, latency, jitter, allocation_timestamp, status)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (str(allocation_id), user_id, source_name, destination_name, requested_bandwidth, requested_latency, requested_jitter, timestamp, status))

    edge_order = 1
    for edge in all_chosen_links: # Assuming path_edges is a list of (u, v, key) tuples from NetworkX
        u, v, key = edge
        cursor.execute("""
            INSERT INTO allocation_paths (allocation_id, edge_order, source_name, destination_name, edge_key, allocation_timestamp, status)
             VALUES (?, ?, ?, ?, ?, ?,?)
        """, (str(allocation_id), edge_order, u, v, str(key), timestamp, status)) # Convert key to string if needed
        edge_order += 1

    conn.commit()
    st.text(f"Bandwidth allocated with path and recorded. Allocation ID: {allocation_id}")
                
    return network_graph



allocate_resources = StructuredTool.from_function(func=allocate_resources, coroutine=aallocate_resources)



def draw_paths(network_graph, all_simple_paths=None, feasible_paths=None, limited_hop_feasible_paths=None):
    """
    The function draws paths in a given network graph.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param all_simple_paths: The list of all simple paths from source node to the destination node in a networkx graph.
    :rtype: List(List)

    :param feasible_paths: The list of all feasible paths from source node to the destination node that satisfy the bandwidth, latency, and jitter constraints in a networkx graph.
    :rtype: List(List)

    :param limited_hop_feasible_paths: The list of all feasible paths from source node to the destination node that satisfy the bandwidth, latency, jitter, and also number of hops constraints in a networkx graph.
    :rtype: List(List)
    """
    paths_with_labels = []
    
    if all_simple_paths:
        paths_with_labels.extend([(path, "All Simple Routes") for path in all_simple_paths])
    if feasible_paths:
        paths_with_labels.extend([(path, "Feasible Routes") for path in feasible_paths])
    if limited_hop_feasible_paths:
        paths_with_labels.extend([(path, "Limited Hop Routes") for path in limited_hop_feasible_paths])

    # if not paths_with_labels:
    #     paths_with_labels.append(([], "No Paths"))

    # st.header("Visualizing Paths on Map")
    # for i, (path, label) in enumerate(paths_with_labels):
    #     st.subheader(f"{label}: {i+1}/{len(paths_with_labels)}")
    #     st.text(f"Path: {path}")
    #     fig = draw_path_multigraph_on_map(langlonggraph, highlight_path=path)
    #     st.plotly_chart(fig)

    num_columns = 2  # You can change this to 4 if you want 4 in a row

    for i in range(0, len(paths_with_labels), num_columns):
        cols = st.columns(num_columns)
        for j in range(num_columns):
            idx = i + j
            if idx >= len(paths_with_labels):
                break
            path, label = paths_with_labels[idx]
            with cols[j]:
                st.subheader(f"Path: {idx + 1}/{len(paths_with_labels)}")
                st.text(f"Path: {path}")
                fig = draw_path_multigraph_on_map(langlonggraph, highlight_path=path)
                st.plotly_chart(fig, use_container_width=True)




async def adraw_paths(network_graph, all_simple_paths = None, feasible_paths=None, limited_hop_feasible_paths=None):
    """
    The function draws paths in a given network graph.

    :param network_graph: The graph to work with. This should be a NetworkX graph object.
    :type network_graph: networkx.Graph

    :param all_simple_paths: The list of all simple paths from source node to the destination node in a networkx graph.
    :rtype: List(List)

    :param feasible_paths: The list of all feasible paths from source node to the destination node that satisfy the bandwidth, latency, and jitter constraints in a networkx graph.
    :rtype: List(List)

    :param limited_hop_feasible_paths: The list of all feasible paths from source node to the destination node that satisfy the bandwidth, latency, jitter, and also number of hops constraints in a networkx graph.
    :rtype: List(List)


    """
    paths_with_labels = []
    
    if all_simple_paths:
        paths_with_labels.extend([(path, "All Simple Routes") for path in all_simple_paths])
    if feasible_paths:
        paths_with_labels.extend([(path, "Feasible Routes") for path in feasible_paths])
    if limited_hop_feasible_paths:
        paths_with_labels.extend([(path, "Limited Hop Routes") for path in limited_hop_feasible_paths])

    # if not paths_with_labels:
    #     paths_with_labels.append(([], "No Paths"))

    # st.header("Visualizing Paths on Map")
    # for i, (path, label) in enumerate(paths_with_labels):
    #     st.subheader(f"{label}: {i+1}/{len(paths_with_labels)}")
    #     st.text(f"Path: {path}")
    #     fig = draw_path_multigraph_on_map(langlonggraph, highlight_path=path)
    #     st.plotly_chart(fig)

    num_columns = 3  # You can change this to 4 if you want 4 in a row

    for i in range(0, len(paths_with_labels), num_columns):
        cols = st.columns(num_columns)
        for j in range(num_columns):
            idx = i + j
            if idx >= len(paths_with_labels):
                break
            path, label = paths_with_labels[idx]
            with cols[j]:
                st.subheader(f"Path: {idx + 1}/{len(paths_with_labels)}")
                st.text(f"Path: {path}")
                fig = draw_path_multigraph_on_map(langlonggraph, highlight_path=path)
                st.plotly_chart(fig, use_container_width=True)
    


draw_paths = StructuredTool.from_function(func=draw_paths, coroutine=adraw_paths)


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


class Agent:
    def __init__(self, llm, tools, network_graph, system):
        self.system = system
        self.network_graph = network_graph
        self.conn = self.create_db()
        agent = StateGraph(AgentState)
        agent.add_node("llm", self.call_openai)
        agent.add_node("action", self.take_action)
        agent.add_conditional_edges("llm", self.exists_action)
        agent.add_edge("action", "llm")
        agent.set_entry_point("llm")
        self.agent = agent.compile()
        self.tools = {t.name: t for t in tools}
        self.llm = llm.bind_tools(tools)
        

    def create_db(self):
        conn = sqlite3.connect('resource_graph.db')
        cursor = conn.cursor()

        cursor.execute(
            '''
            CREATE TABLE IF NOT EXISTS allocations (
            allocation_id TEXT PRIMARY KEY,
            user_id TEXT,
            source_name TEXT,
            destination_name TEXT,
            bandwidth REAL,
            latency INTEGER,
            jitter INTEGER,
            allocation_timestamp TEXT,
            status TEXT,
            notes TEXT)
            '''
        )
        
        cursor.execute(
            '''
            CREATE TABLE IF NOT EXISTS allocation_paths (
            path_id INTEGER PRIMARY KEY AUTOINCREMENT,
            allocation_id TEXT,
            edge_order INTEGER,
            source_name TEXT,
            destination_name TEXT,
            edge_key TEXT,
            allocation_timestamp TEXT,
            status TEXT,
            FOREIGN KEY (allocation_id) REFERENCES allocations(allocation_id))
            '''
        )
        
        
        cursor.execute('''CREATE INDEX IF NOT EXISTS idx_alloc_source_node ON allocations (source_name);''')
        cursor.execute('''CREATE INDEX IF NOT EXISTS idx_alloc_destination_node ON allocations (destination_name);''')
        cursor.execute('''CREATE INDEX IF NOT EXISTS idx_alloc_status ON allocations (status);''')
        cursor.execute('''CREATE INDEX IF NOT EXISTS idx_alloc_timestamp ON allocations (allocation_timestamp);''')
        cursor.execute('''CREATE INDEX IF NOT EXISTS idx_alloc_timestamp_edges ON allocation_paths (allocation_timestamp);''')
        cursor.execute('''CREATE INDEX IF NOT EXISTS idx_path_allocation_id ON allocation_paths (allocation_id)''')
        print('Database Created')
        return conn

    def call_openai(self, state:AgentState):
        messages = state['messages']
        if self.system:
            messages = [SystemMessage(content=self.system)] + messages
        message = self.llm.invoke(messages)
        return {'messages': [message]}
        

    def exists_action(self, state: AgentState):
        result = state['messages'][-1]
        if(len(result.tool_calls)) > 0:
            return 'action'
        else:
            return END
        # return len(result.tool_calls) > 0

    def take_action(self, state:AgentState):
        tool_calls = state['messages'][-1].tool_calls
        results = []
        for t in tool_calls:
            # print(f"\n\nCalling: {t}")
            if not t['name'] in self.tools:      # check for bad tool name from LLM
                print("\n ....bad tool name....")
                tool_result = "bad tool name, retry"  # instruct LLM to retry if bad
            else:
                # print(t, t['args'], type(t['args']))
                # result = self.tools[t['name']].invoke(t['args'])
                tool_result = self.tools[t['name']].invoke({
                    "network_graph": self.network_graph,  # Pass the actual graph object here
                    "source_name": t['args'].get("source_name"), # Extract source_name from LLM args
                    "destination_name": t['args'].get("destination_name"), # Extract destination_name from LLM args
                    "path_nodes_list": t['args'].get("path_nodes_list"), # Extract path_nodes_list from LLM args
                    "network_graph_adjacency_matrix": self.network_graph.adj, # t['args'].get("network_graph_adjacency_matrix"),
                    "requested_bandwidth": t['args'].get("requested_bandwidth"),
                    "requested_latency": t['args'].get("requested_latency"),
                    "requested_jitter": t['args'].get("requested_jitter"),
                    "all_simple_paths":t['args'].get("all_simple_paths"),
                    "feasible_paths":t['args'].get("feasible_paths"),
                    "limited_hop_feasible_paths":t['args'].get("limited_hop_feasible_paths"),
                    "best_feasible_path":t['args'].get("best_feasible_path"),
                    "hop_count":t['args'].get("hop_count"),
                    "conn": self.conn,
                    "user_id":t['args'].get("user_id")
                    
                })
            
                # print('Intermediate Result :', result)
            results.append(ToolMessage(tool_call_id=t['id'], name=t['name'], content=str(tool_result)))
        # print("Back to the model!")
        return {'messages': results}
    


prompt = """

    **Your Goal:**  - To answer user queries related to graph analysis on a given network graph(Assume it is an MPLS backnone network), such as:
                Edge/Link existence, edge/Link distance, Path/Route Feasibility, Path/Route Feasiblity with max and min hops etc.,
                            OR
                    - Allocate resources if the user asks, if the they are available.
                    

                    **Pay close attention to the user's query and answer exactly what is asked, nothing more, nothing less.**
                    IMPORTANT: - DONOT ALLOCATE RESOURCES WITHOUT TAKING USERS PERMISSION. 
                            - ALL PATH/LINK RELATED QUERIES "MUST PRINT and then DRAW PATHS", 
                                USE 'draw_paths' TOOL BY PASSING NECESSARY ARGUMENTS.
                            - Allocation Queries need not draw.
                

    **Your Process:**
    0. 
        a. You are given a "network graph", which is a multigraph, with 
            i: edge properties: 
                    distance, 
                    max_bandwidth, 
                    available_bandwith, 
                    jitter, and 
                    latency.
            ii: Nodes are city names.
        b. You are also given network graph's adjacency matrix in a dictionary format.
        
    1. **Query Analysis & Type Identification:** Carefully examine the user's query. Determine the *type* of query based on keywords and the question asked:

        * **Type 1a: Shortest Path Query:** If the query asks for the *shortest*, *quickest*, or *fastest* path between two specific locations (nodes).
            * **Keywords:** "shortest," "quickest," "fastest", "shortest way," "quickest way," "fastest way," "path from...to...", "way to get from...to...".
            * **Identify:** Source Name, Destination Name.
            * **Example Queries:** "What is the shortest path...", "Quickest way to get...", "Fastest route from..."
        * ** Human Response: ** Not required.

        * **Type 1b: All Simple Paths Query:** If the query asks for *all simple paths* between two specific locations.
            * **Keywords:** "all paths," "all simple paths," "all ways," "list all paths," "find all paths". 
            * **Identify:** Source Name, Destination Name.
            * **Example Queries:** "What are all simple paths...", "List all paths from...to...", "Find all ways to get from...to..."
        * ** Human Response: ** Not required.

        * **Type 1c: Adjacency Matrix Query:** If the query is *not* asking for paths between two locations (doesn't fit Type 1a or 1b criteria), assume it's a general graph query answerable by the adjacency matrix. Feasibility is not relevant for this type.
            * **Keywords:** "connections," "connected," "neighbors," "adjacent," "matrix," "graph information," "relationships".
            * **Example Queries:** "Tell me about the connections...", "Is node A connected to node B?", "What is the adjacency matrix...", "Graph information..."
        * ** Human Response: ** Not required.
        
        * **Type 1d: Feasibility Check Query:** If the query is asking for availability of a path from a source to destination with specific bandwidth, latency, and jitter.
            * **Keywords:** "feasible," "feasibility," "available," "availability,".
            * **Example Queries:** "IS THERE a path with bandwidth between ", "IS THERE a feasible path with bandwidth, jitter, and latency between", "WHAT is the BEST POSSIBLE path with bandwidth, jitter, and latency between", "CAN resources be allocated between source and destination with bandwidth, jitter, and latency between".
        * ** Human Response: ** Not required.

        * **Type 1e: Feasibility with limited hops Query:** If the query is asking for availability of a path from a source to destination with specific bandwidth, latency, jitter, and with specific number of hops.
            * **Keywords:** "feasible," "feasibility," "available," "availability,", "hops", "number of hops".
            * **Example Queries:** "IS THERE a path with bandwidth between and hops less than", "IS THERE a feasible path with bandwidth, jitter, and latency between and hops equal to", "WHAT is the BEST POSSIBLE path with bandwidth, jitter, and latency between and hops less than", "CAN resources be allocated between source and destination with bandwidth, jitter, and latency between with hops".
        * ** Human Response: ** Not Required.

        * **Type 2: Allocate Resources:** If the query is asking for resource allocation from a source to destination with specific bandwidth, latency, and jitter.
            * **Keywords:** "allocate," "assign," "reserve," "book,".
            * **Example Queries:** "ALLOCATE a path with bandwidth between ", "ASSIGN a feasible path with bandwidth, jitter, and latency between", "RESERVE best possible path with bandwidth, jitter, and latency between".
        * ** Human Response: ** Required **.

        ** Always use right number of arguments and also right type of arguments for each tool call **        
            
            
        **Important:**  After analyzing the query,
                        **Explicitly determine if it's Type 1a, Type 1b, Type 1c, Type 1d, or Type 2.**
                        **ANSWER ONLY WHAT THE QUERY TYPE DICTATES.**
                        **Do not provide shortest path information if the query is for all simple paths, and vice versa.**
                        **DO NOT USE EXTERNAL GRAPHS, USE ONLY THE GIVEN GRAPH.**
                ** If the query is to allocate resources, then begin by finding with all simple paths **

    2. **Tool Selection based on Query Type:**

        * **If Query Type is 1a (Shortest Path):** Use the **Shortest Path Tool**.
        * **If Query Type is 1b (All Simple Paths):** Use the **All Simple Paths Tool**.
        * **If Query Type is 1c (Adjacency Matrix):** Use the **Adjacency Matrix**.
        * **Multiple Calls Allowed (for Pathfinding Tools):** For Type 1a or 1b queries, you can use the respective pathfinding tool multiple times (max 5) if needed for complex queries. Distance calculations are performed after paths are found. The Adjacency Matrix Tool is typically used once per Type 2 query.

        * **If Query Type is 1d (Feasibility Check)**: You have access to all the tools EXCEPT Allocate Resources.
            **From the user query, identify source name, destination name, required bandwidth, required jitter, required latency**
                ** Identify all simple paths from source to destination **
                ** Call check paths feasibility with all simple paths, requested bandwidth, latency, and jitter.
                ** Store all feasible paths that are feasibility**
                ** Print and Draw all feasible paths by calling draw_paths tool with network graph and all feasible paths parameter

        * **If Query Type is 1e (Feasibility Check with limited hops)**: For Type 1c queries, you have access to all the tools EXCEPT Allocate Resources.
            **From the user query, identify source name, destination name, required bandwidth, required jitter, required latency**
                ** Identify all simple paths from source to destination **
                ** Call check paths feasibility with all simple paths, requested bandwidth, latency, and jitter.
                ** Store all feasible paths that are feasibility**
                ** Find all the feasible paths with hop constraint
                ** Print and Draw all feasible paths with hop constraint by calling draw_paths tool
        

        * **If Query Type is 2 (Allocate Resources)**: For Type 2 queries, you have access to all the tools.
            **From the user query, identify source name, destination name, required bandwidth, required jitter, required latency**
                ** network graph is an important part in the operations
                ** Identify all simple paths from source to destination **
                ** Call check paths feasibility with all simple paths, requested bandwidth, latency, and jitter.
                ** Store all feasible paths that are feasibility**
                ** Pick the path with less distance, which is called as best_feasible_path **
            ** Ask the human whether to allocate resources for the best_feasible_path **
            ** If the response is **YES** then continue with allocating resources, otherwise end the process.
                ** Use this best_feasible_path to allocate resources**
        * **There can also be mix : ** Few Queries might also require invoking multiple tools(Like feasibility check, all simple paths distances, and allocate resources)


    3. **Answer Generation based on Query Type:**

        * **If Query Type was 1a (Shortest Path):** Present **ONLY** the shortest path (list of nodes) and its distance.
            * **Example Answer:** "The shortest path from [Source] to [Destination] is: [Shortest Path Nodes]. The distance is: [Shortest Path Distance]."
            * **Print and Draw path:** Later print and draw the path

        * **If Query Type was 1b (All Simple Paths):** Present **ONLY** all simple paths (list of lists of nodes) and their corresponding distances. Clearly label each path and its distance.
            * **Example Answer:** "All simple paths from [Source] to [Destination] are:
            Path 1: [Path 1 Nodes], Distance: [Path 1 Distance]
            Path 2: [Path 2 Nodes], Distance: [Path 2 Distance]
            ... and so on."
            * **Print and Draw path:** Later print and draw the path

        * **If Query Type was 1c (Adjacency Matrix):** Use the adjacency matrix to answer the query. Provide information relevant to the question based on the matrix.
            * **Example Answer:** "Based on the adjacency matrix, [Node A] is directly connected to [Node B] and [Node C]. [Node D] is not directly connected to [Node A]. [Further analysis based on the query]."

        * **If Query Type was 1d (Feasibility Check):** Present **ONLY** the feasible paths (list of nodes), If nothing is found then specify.
            * **Example Answer:** There are feasible paths from Hyderabad to Chennai with the specified requirements. The feasible paths are:

                1. Path: **Hyderabad -> Bangalore -> Chennai**
                2. Path: **Hyderabad -> Delhi -> Chennai** 

                Both paths meet the bandwidth, latency, and jitter requirements.
            * **Print and Draw path:** Later print and draw the path
                
        * **If Query Type was 1d (Feasibility Check with Limited Hops):** Present **ONLY** the feasible paths (list of nodes), If nothing is found then specify.
            * **Example Answer:** There are feasible paths from Hyderabad to Chennai with less than or equal to 2 hops. The feasible paths are:

                1. Path: **Hyderabad -> Bangalore -> Chennai**
                2. Path: **Hyderabad -> Chennai** 

                Both paths meet the bandwidth, latency, and jitter requirements as well.
            * **Print and Draw path:** Later print and draw the path

        * **If Query Type was 2 (Allocate Resources):** Present the **BEST** Feasible path, say that the resources are allocated and draw the path.
            * **Example Answer:** The requested resources are allocated between [Source node] and [Destination Node] along the [Path].
    """


abot = Agent(llm, [get_shortest_path, get_path_distance, find_all_simple_paths, check_paths_feasibility, allocate_resources, get_permission_for_resource_allocation, feasibile_paths_with_limited_hops, draw_paths], network_graph, system=prompt)

col1, col2 = st.columns(2)
with col1:
    source = st.selectbox("Select source city", list(network_graph.nodes()))
with col2:
    destination = st.selectbox("Select destination city", list(network_graph.nodes()))
col3, col4 = st.columns(2)
with col3:
    bandwidth = int(st.number_input('Enter requested bandwidth', step = 1))
with col4:
    jitter = int(st.number_input('Enter requested jitter', step = 1))
col5, col6 = st.columns(2)
with col5:
    latency = int(st.number_input('Enter requested latency', step = 1))
with col6:
    hops = int(st.number_input('Enter the hop limit', step = 1))

options = (
    f'What is the shortest route between {source} and {destination}',
    f'In the given graph, what is the shortest route from {source} to {destination} and what is its distance?',
    f'What are all the routes between {source} and {destination}',
    f'What are all the routes between {source} and {destination} with number of hops less than or equal to {hops}?',
    f'Is there a route from {source} to {destination} with bandwidth {bandwidth} Gbps, jitter {jitter}, and latency {latency}?',
    f'Is there a route from {source} to {destination} with bandwidth {bandwidth}, jitter {jitter}, latency {latency} with number of hops less than or equal to {hops}?',
    f'In the given MPLS network, allocate resources from {source} to {destination} with bandwidth {bandwidth} Gbps, jitter {jitter}, and latency {latency}?'
)



query = st.selectbox("Select operation", options)

if st.button("Run Supervisor", use_container_width=True):
    
    st.write("Supervisor Agent is running...")
    st.markdown("#### Query : " + query)
    messages = [HumanMessage(content=query)]
    result = abot.agent.invoke({"messages": messages})
    st.markdown(result['messages'][-1].content)
    # st.json(result)
    # st.markdown(result['messages'][-1].content)

if st.button("Display tables in DB", use_container_width=True):
    with abot.conn:  # Ensures connection is committed and closed properly
        cursor = abot.conn.cursor()

        st.write("### Allocations Table")
        allocations_df = pd.read_sql_query("SELECT * FROM allocations", abot.conn)
        st.table(allocations_df)

        st.write("### Allocation Paths Table")
        paths_df = pd.read_sql_query("SELECT * FROM allocation_paths", abot.conn)
        st.table(paths_df)

    st.success("Database connection closed.")
